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


def canonical(tree):
    # Reparse-free identity for ordinary formatting and alias case differences.
    return tree.sql(dialect="sqlite", normalize=True).rstrip(";").lower()


def words(value):
    return {w.rstrip("s") for w in re.findall("[a-z]+", value.lower()) if len(w) > 1}


def fit(tree, obs):
    """Rank SQL semantics against public output labels and question wording."""
    question = obs["task"]["question"].lower()
    expected = obs["example"]["columns"]
    def simple(value):
        return re.sub(r'[\s"`\[\]]|\b\w+\.', '', value).lower()
    columns = [simple(e.unalias().sql()) for e in tree.selects]
    labels = [simple(v) for v in expected]
    alignment = sum(a == b for a, b in zip(columns, labels)) / max(1, len(labels))
    score = 5 * alignment - 3 * abs(len(columns) - len(labels))
    distinct_requested = bool(re.search(r'\b(distinct|different|unique|without duplicates)\b', question))
    if tree.args.get("distinct"):
        score += 1.7 if distinct_requested else -0.85
    if tree.args.get("order") and not obs["ordered"]:
        score -= 0.15
    for literal in tree.find_all(exp.Literal):
        if literal.is_string:
            token = literal.name.lower().strip("%")
            score += 0.5 if token and token in question else -0.45
    return score


def additional_edits(tree, question, example):
    if not isinstance(tree, exp.Select):
        return
    q = question.lower()
    if tree.args.get("distinct"):
        plain = tree.copy()
        plain.set("distinct", None)
        yield plain
    # Keep aliases referenced by ORDER BY when dropping extra outputs.
    if len(tree.selects) > len(example["columns"]):
        wanted = [x.lower() for x in example["columns"]]
        values = []
        for label in wanted:
            options = [v for v in tree.selects if v.unalias().name.lower() == label
                       or v.unalias().sql().lower() == label]
            if not options:
                break
            values.append(options[0])
        if len(values) == len(wanted):
            slim = tree.copy()
            for order in slim.find_all(exp.Ordered):
                for expr in tree.selects:
                    if expr.alias and order.this.name.lower() == expr.alias.lower():
                        order.set("this", expr.unalias().copy())
            yield slim.select(*values, append=False)
    # Remove restrictive joins that contribute no output, predicate or grouping.
    joins = tree.args.get("joins", [])
    for i, join in enumerate(joins):
        table = join.this
        if not isinstance(table, exp.Table):
            continue
        trial = tree.copy()
        trial.set("joins", [j.copy() for k, j in enumerate(joins) if k != i])
        if any(c.table.lower() == table.alias_or_name.lower() for c in trial.find_all(exp.Column)):
            continue
        yield trial
    if tree.args.get("where"):
        plain = tree.copy()
        plain.set("where", None)
        yield plain
    for having in tree.find_all(exp.Having):
        count = having.find(exp.Count)
        number = having.find(exp.Literal)
        if count and number and number.is_int:
            # Count groups of the projected entity. Nested counts often group a foreign key instead.
            projected = [e.unalias() for e in tree.selects if isinstance(e.unalias(), exp.Column)]
            if projected and tree.args.get("from"):
                minimal = exp.select(*[e.copy() for e in projected]).from_(tree.args["from"].this.copy())
                predicate = having.this.copy()
                for agg in list(predicate.find_all(exp.Count)):
                    agg.replace(exp.Count(this=exp.Star()))
                yield minimal.group_by(*projected).having(predicate)
    if re.search(r'\b(never|not|no)\b', q) and len(joins) == 1 and tree.args.get("where"):
        # An inequality on a joined row does not exclude entities having another matching row.
        left = tree.args.get("from")
        if left and isinstance(left.this, exp.Table):
            join = joins[0]
            where = tree.args["where"].this.copy()
            if isinstance(where, (exp.NEQ, exp.Not)):
                where = exp.EQ(this=where.this.copy(), expression=where.expression.copy()) if isinstance(where, exp.NEQ) else where.this.copy()
            if join.args.get("on"):
                sub = exp.select("1").from_(join.this.copy()).where(join.args["on"].copy()).where(where)
                yield exp.select(*tree.selects).from_(left.this.copy()).where(exp.not_(exp.Exists(this=sub)))


def ident(s):
    return '"' + s.replace('"', '""') + '"'


def literal(s):
    return "'" + s.replace("'", "''") + "'"


def probe_sql(schema, question):
    # Compare column values to delimited words in the actual question on the
    # public instance. Return at most eight provenance-tagged matches.
    phrase = " " + " ".join(re.findall(r"[\w]+|[^\w\s]", question.casefold())) + " "
    queries = []
    for t in schema:
        for c in t["columns"]:
            if "INT" in c["type"].upper() or c["pk"]:
                continue
            value = ident(c["name"])
            q = ("SELECT DISTINCT " + literal(t["name"]) + " AS t, " + literal(c["name"])
                 + " AS c, trim(" + value + ") AS v FROM " + ident(t["name"])
                 + " WHERE length(trim(" + value + ")) BETWEEN 2 AND 80 AND instr("
                 + literal(phrase) + ", ' ' || lower(trim(" + value + ")) || ' ') > 0")
            if sum(map(len,queries)) + len(q) > 14000:
                break
            queries.append(q)
    if queries:
        sql = "SELECT t,c,v FROM (" + " UNION ALL ".join(queries) + ") ORDER BY length(v) DESC,t,c LIMIT 8"
        if len(sql.encode()) <= 16000:
            return sql


def grounded_edits(obs, schema, hits, seed):
    """Construct connected FROM clauses for public columns and grounded predicates."""
    from collections import deque
    tables = {t["name"]:t for t in schema}
    owners = {}
    graph = {t:[] for t in tables}
    for t, info in tables.items():
        for c in info["columns"]:
            owners.setdefault(c["name"].lower(), []).append((t,c["name"]))
        for fk in info["foreign_keys"]:
            dest = next((n for n in tables if n.lower() == fk["table"].lower()), None)
            if dest:
                graph[t].append((dest,fk["from"],fk["to"]))
                graph[dest].append((t,fk["to"],fk["from"]))
    q = obs["task"]["question"].lower()
    qwords = words(q)
    mentioned = {t.name.lower() for t in seed.find_all(exp.Table)} if seed is not None else set()
    wanted = []
    fields = []
    group = []
    agg = False
    for label in obs["example"]["columns"]:
        m = re.fullmatch(r"(count|min|max|sum|avg)\(\s*(distinct\s+)?([\w.*]+)\s*\)", label, re.I)
        name = (m[3] if m else label).split(".")[-1].lower()
        if name == "*" and m:
            field = "*"
        elif name in owners:
            t,c = max(owners[name], key=lambda item: (len(words(item[0]) & qwords),item[0].lower() in mentioned))
            wanted.append(t)
            field = ident(t)+"."+ident(c)
        else:
            return
        if m:
            fields.append(m[1]+"("+("DISTINCT " if m[2] else "")+field+")")
            agg = True
        else:
            fields.append(field)
            group.append(field)
    filters = []
    for t,c,v in hits:
        if t not in tables or (t,c) not in owners.get(c.lower(),[]) or str(v).lower() in {"the","an","and","in","as","at","is","by","for","on","or","of"}:
            continue
        filters.append((t,ident(t)+"."+ident(c)+" = "+literal(str(v))))
    options = [filters[:1],filters[1:2],filters[:2],[]] if filters else [[]]
    for selected in options:
        needed = list(dict.fromkeys(wanted+[t for t,_ in selected]))
        if not needed:
            ranked = sorted(tables,key=lambda t:(len(qwords & words(t)),t.lower() in mentioned),reverse=True)
            needed = ranked[:1]
        if not needed:
            continue
        root = needed[0]
        joined = {root}
        clause = ident(root)
        for target in needed[1:]:
            queue = deque((t,[]) for t in sorted(joined))
            visited = set(joined)
            while queue:
                t,path = queue.popleft()
                if t == target:
                    for a,b,c,d in path:
                        clause += " JOIN "+ident(b)+" ON "+ident(a)+"."+ident(c)+" = "+ident(b)+"."+ident(d)
                        joined.add(b)
                    break
                for b,c,d in graph[t]:
                    if b not in visited:
                        queue.append((b,path+[(t,b,c,d)]))
                        visited.add(b)
        if not set(needed) <= joined:
            continue
        unique = bool(re.search(r'\b(distinct|unique|different)\b',q)) and not agg
        sql = "SELECT "+("DISTINCT " if unique else "")+", ".join(fields)+" FROM "+clause
        if selected:
            sql += " WHERE "+" AND ".join(x for _,x in selected)
        if agg and group:
            sql += " GROUP BY "+", ".join(group)
        yield sql, len(selected)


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
        hints = Counter(tools.get("repair_hint", []))
        if self.hints and "repair_hint" not in tools:
            return {"tool": "repair_hint"}
        trees = {sql: query_tree(sql) for sql in checked}
        question = obs["task"]["question"]
        def quality(sql):
            tree = trees.get(sql)
            return fit(tree, obs) + (0.22 if sql in hints else 0) if tree is not None else -100
        matches = [sql for sql in checked if checked[sql]["matches_example"]]
        fallback = max(checked, key=lambda s: (rank(s), quality(s)))
        best = max(matches, key=quality) if matches else fallback
        if not obs["remaining"]:
            return {"tool": "submit", "sql": best}
        seen = {canonical(t) for t in trees.values() if t is not None}
        for sql, votes in hints.most_common():
            tree = query_tree(sql)
            if tree is not None and canonical(tree) not in seen and len(sql.encode()) <= 16000:
                return {"tool": "check", "sql": sql}
        if not self.edit:
            return {"tool": "submit", "sql": best}
        # Safely compile transformations only from observed SQL. Search diverse
        # source drafts rather than repeatedly editing the last generated query.
        seeds = [sql for sql in checked if sql == original or sql in hints]
        seeds.sort(key=lambda sql: (checked[sql]["matches_example"], rank(sql), quality(sql)), reverse=True)
        candidates = {}
        if not matches and "schema" in tools and obs["remaining"] >= 3 and "execute" not in tools:
            probe = probe_sql(tools["schema"], question)
            if probe:
                return {"tool": "execute", "sql": probe}
        if not matches and "schema" in tools:
            hits = tools.get("execute", {}).get("rows", [])
            generated = grounded_edits(obs, tools["schema"], hits, trees[seeds[0]])
            for sql, predicates in generated:
                t = query_tree(sql)
                if t is not None and canonical(t) not in seen:
                    candidates[sql] = fit(t, obs) + (1.2 if predicates else -0.1) + predicates * 0.05

        for pos, sql in enumerate(seeds):
            tree = trees[sql]
            if tree is None:
                continue
            variants = list(additional_edits(tree, question, example))
            if "schema" in tools:
                variants.extend(query_tree(v) for v in edits(sql, checked[sql], example, question, tools["schema"]))
            for variant in variants:
                if variant is None:
                    continue
                key = canonical(variant)
                rendered = variant.sql(dialect="sqlite")
                if key in seen or len(rendered.encode()) > 16000:
                    continue
                # Evidence for the parent matters when new SQL differs by a single edit.
                score = fit(variant, obs) + (0.22 if sql in hints else 0) - pos * 0.015
                if matches and (not checked[sql]["matches_example"] or score <= quality(best) + 0.05):
                    continue
                candidates[rendered] = max(candidates.get(rendered, -1000), score)
        if not matches and "schema" not in tools:
            return {"tool": "schema"}
        if candidates:
            return {"tool": "check", "sql": max(candidates, key=candidates.get)}
        return {"tool": "submit", "sql": best}



def create_agent(checkpoint=None):
    return Agent(json.loads(checkpoint.read_text()) if checkpoint else {})
