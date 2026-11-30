"""Feedback-directed SQLite repair. All episode state comes from the public trace."""
from collections import Counter
import json
import re

import sqlglot
from sqlglot import exp


def query_tree(sql):
    try:
        expressions = sqlglot.parse(sql, read="sqlite")
        if len(expressions) == 1 and isinstance(expressions[0], exp.Query):
            return expressions[0]
    except (ValueError, RecursionError, sqlglot.errors.SqlglotError):
        pass
    return None


def edits(sql, feedback, example, question, schema):
    tree = query_tree(sql)
    if not isinstance(tree, exp.Select):
        return
    # Align output columns with public labels only when the identifier belongs
    # to a unique table in the outer query's actual FROM/JOIN scope.
    scope = {}
    for table in tree.find_all(exp.Table):
        if table.find_ancestor(exp.Select) is tree:
            scope[table.alias_or_name] = table.name.lower()
    columns = {t["name"].lower(): {c["name"].lower() for c in t["columns"]} for t in schema}
    projected = tree.copy()
    targets = []
    for label in example["columns"]:
        # Accept only a column or a simple aggregate, never arbitrary label SQL.
        aggregate = re.fullmatch(r"(count|min|max|sum|avg)\(\s*(distinct\s+)?([\w.*]+)\s*\)", label, re.I)
        name = (aggregate[3] if aggregate else label).rsplit(".", 1)[-1].lower()
        if aggregate and name == "*":
            value = exp.Star()
        else:
            owners = [a for a, t in scope.items() if name in columns.get(t, set())]
            if not owners:
                joins = []
                for table in schema:
                    target = table["name"].lower()
                    if name not in columns[target] or target in scope.values():
                        continue
                    for alias, source in scope.items():
                        for t in schema:
                            for fk in t["foreign_keys"]:
                                pair = (t["name"].lower(), fk["table"].lower())
                                if pair == (source, target):
                                    joins.append((alias, fk["from"], target, fk["to"]))
                                elif pair == (target, source):
                                    joins.append((alias, fk["to"], target, fk["from"]))
                joins = list(dict.fromkeys(joins))
                if len(joins) == 1:
                    alias, left, target, right = joins[0]
                    condition = exp.column(left, table=alias, quoted=True).eq(exp.column(right, table=target, quoted=True))
                    projected = projected.join(exp.to_table(target), on=condition)
                    scope[target] = target
                    owners = [target]
            if not owners:
                break
            value = exp.column(name, table=owners[0], quoted=True)
        if aggregate:
            if aggregate[2]:
                value = exp.Distinct(expressions=[value])
            value = exp.func(aggregate[1], value)
        targets.append(value)
    if targets and len(targets) == len(example["columns"]):
        projected = projected.select(*targets, append=False)
        yield projected.sql(dialect="sqlite")
        groups = [v for v in targets if not isinstance(v, exp.AggFunc)]
        if groups and len(groups) < len(targets) and not projected.args.get("group"):
            yield projected.group_by(*groups).sql(dialect="sqlite")
    if feedback["ok"]:
        distinct = tree.copy()
        distinct.set("distinct", None if tree.args.get("distinct") else exp.Distinct())
        yield distinct.sql(dialect="sqlite")
    for op in tree.find_all(exp.Ordered):
        flipped = tree.copy()
        node = next(flipped.find_all(exp.Ordered))
        node.set("desc", not op.args.get("desc"))
        node.set("nulls_first", not node.args["desc"])
        yield flipped.sql(dialect="sqlite")
        break
    if re.search(r'\b(how many|number of|count)\b', question, re.I):
        yield tree.select(exp.Count(this=exp.Star()), append=False).sql(dialect="sqlite")


class Agent:
    def __init__(self, config):
        self.hints = config.get("hints", True)
        self.edit = config.get("edits", True)

    def act(self, obs):
        original = obs["issue_sql"]
        history = obs["history"]
        checked = {e["sql"]: e["observation"] for e in history if e["tool"] == "check"}
        if not history:
            return {"tool": "check", "sql": original}

        tools = {e["tool"]: e["observation"] for e in history}
        example = obs["example"]
        def rank(sql):
            r = checked[sql]
            return (r["ok"], len(r["columns"]) == len(example["columns"]),
                    -abs(r["row_count"] - example["row_count"]))
        best = max(checked, key=rank)
        if obs["remaining"]:
            if self.hints and "repair_hint" not in tools:
                return {"tool": "repair_hint"}
            hints = Counter(tools.get("repair_hint", []))
            def eligible(sql):
                return (sql not in checked and len(sql.encode()) <= 16000
                        and query_tree(sql) is not None)
            for sql, _ in hints.most_common():
                if eligible(sql):
                    return {"tool": "check", "sql": sql}
            for sql in [*hints, *checked]:
                if sql in checked and checked[sql]["matches_example"]:
                    return {"tool": "submit", "sql": sql}
            if self.edit:
                if "schema" not in tools:
                    return {"tool": "schema"}
                for sql in sorted(checked, key=rank, reverse=True):
                    for candidate in edits(sql, checked[sql], example, obs["task"]["question"], tools["schema"]):
                        if eligible(candidate):
                            return {"tool": "check", "sql": candidate}
        for sql in [*tools.get("repair_hint", []), *checked]:
            if sql in checked and checked[sql]["matches_example"]:
                return {"tool": "submit", "sql": sql}
        return {"tool": "submit", "sql": best}


def create_agent(checkpoint=None):
    return Agent(json.loads(checkpoint.read_text()) if checkpoint else {})
