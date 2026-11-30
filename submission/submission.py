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
    return score + 1.5 * preference(tree.sql(dialect="sqlite"), question)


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


def rejoin(tree, schema, question):
    """Rebuild a flat SELECT's FROM tree using referenced columns and declared FK edges."""
    from collections import deque
    if not isinstance(tree, exp.Select) or len(list(tree.find_all(exp.Select))) != 1:
        return
    tablemap = {t["name"].lower(): t for t in schema}
    cols = {n: {c["name"].lower() for c in t["columns"]} for n,t in tablemap.items()}
    aliases = {t.alias_or_name.lower():t.name.lower() for t in tree.find_all(exp.Table)}
    if not aliases or len(set(aliases.values())) != len(aliases):
        return
    graph = {t:[] for t in cols}
    for t, data in tablemap.items():
        for fk in data["foreign_keys"]:
            n = fk["table"].lower()
            if n in graph:
                graph[t].append((n,fk["from"],fk["to"]))
                graph[n].append((t,fk["to"],fk["from"]))
    prepared = tree.copy()
    prepared.set("joins", None)
    prepared.set("from", None)
    needed = []
    out_alias = {x.alias.lower() for x in tree.selects if x.alias}
    for column in prepared.find_all(exp.Column):
        name = column.name.lower()
        if not column.table and name in out_alias:
            continue
        candidates = [n for n in cols if name in cols[n]]
        if not candidates:
            return
        owner = aliases.get(column.table.lower())
        if owner not in candidates:
            owner = max(candidates, key=lambda n:(n in aliases.values(),len(words(n)&words(question))))
        column.set("table",exp.to_identifier(owner, quoted=True))
        needed.append(owner)
    indicated = [t for t in aliases.values() if words(t) <= words(question) and words(t)]
    if not needed:
        needed = indicated or list(aliases.values())[:1]
    if not needed:
        return
    for targets in [needed, needed + indicated]:
        root = targets[0]
        trial = prepared.from_(exp.Table(this=exp.to_identifier(root, quoted=True)))
        joined = {root}
        for target in dict.fromkeys(targets):
            if target in joined:
                continue
            queue = deque((t,[]) for t in sorted(joined))
            seen = set(joined)
            while queue:
                t,path = queue.popleft()
                if t == target:
                    for a,b,c,d in path:
                        left = exp.column(c,table=a,quoted=True)
                        right = exp.column(d,table=b,quoted=True)
                        trial = trial.join(exp.Table(this=exp.to_identifier(b,quoted=True)), on=left.eq(right))
                        joined.add(b)
                    break
                for b,c,d in graph.get(t,[]):
                    if b not in seen:
                        seen.add(b)
                        queue.append((b,path+[(t,b,c,d)]))
        if set(targets) <= joined:
            yield trial


def shape_score(tree, question):
    q = question.lower()
    tokens = words(q)
    score = 0
    for t in tree.find_all(exp.Table):
        related = words(t.name) & tokens
        score += 0.30 if related else -0.27
    for j in tree.find_all(exp.Join):
        on = j.args.get("on")
        if isinstance(on, exp.EQ) and isinstance(on.this, exp.Column) and isinstance(on.expression, exp.Column):
            a,b=on.this.name.lower(),on.expression.name.lower()
            if a == b:
                score += 0.12
            elif not ({a,b} & {"id","code","name"}) and not (words(a)&words(b)-{"id","code","name"}):
                score -= 0.6
        score -= 0.22
    if re.search(r'\b(never|not|without|no)\b', q):
        score += 1.5 if any(tree.find(kind) for kind in (exp.Not, exp.Except, exp.NEQ)) else -1.0
    for count in tree.find_all(exp.Count):
        if isinstance(count.this,exp.Distinct):
            score += 0.5 if re.search(r'\b(distinct|different|unique)\b',q) else -0.5
    for lim in tree.find_all(exp.Limit):
        if not re.search("most|least|first|last|top|highest|lowest|largest|smallest|maximum|minimum|youngest|oldest|latest|earliest|greatest|fewest|one |best|worst|shortest|longest",q):
            score -= 0.8
    return score


def semantic_variants(tree, question, labels):
    if not isinstance(tree, exp.Select):
        return
    q = question.lower()
    # SQLite DISTINCT is often introduced in joins w/o a uniqueness request.
    # Offer ordinary counts when the example's declared aggregate specifies it.
    for i,node in enumerate(tree.find_all(exp.Count)):
        if re.search(r"count\(\*\)", " ".join(labels), re.I) and not isinstance(node.this, exp.Star):
            t=tree.copy()
            list(t.find_all(exp.Count))[i].set("this", exp.Star())
            yield t
    for i,node in enumerate(tree.find_all(exp.Cast)):
        t=tree.copy()
        n=list(t.find_all(exp.Cast))[i]; n.replace(n.this.copy())
        yield t
    # Strict/inclusive comparisons are distinguishable on boundary-valued rows.
    comparators = [(exp.GTE,exp.GT,r"more than|above|greater than|over|higher than"),
                   (exp.LTE,exp.LT,r"less than|below|under|lower than|fewer than"),
                   (exp.GT,exp.GTE,r"at least|no less than"),
                   (exp.LT,exp.LTE,r"at most|no more than")]
    for old,new,clue in comparators:
        if re.search(clue,q):
            for i,item in enumerate(tree.find_all(old)):
                t=tree.copy()
                n=list(t.find_all(old))[i]; n.replace(new(this=n.this.copy(),expression=n.expression.copy()))
                yield t
    # Repair composite names or padded LIKE constants.
    for i,eq in enumerate(tree.find_all(exp.EQ)):
        l,r=eq.this,eq.expression
        if isinstance(l,exp.Column) and isinstance(r,exp.Literal) and r.is_string:
            tokens=r.name.split()
            if len(tokens)==2:
                t=tree.copy(); n=list(t.find_all(exp.EQ))[i]
                if re.search(r'last|lname|surname',l.name,re.I):
                    n.set("expression",exp.Literal.string(tokens[1]));yield t
                elif re.search(r'first|fname|given',l.name,re.I):
                    n.set("expression",exp.Literal.string(tokens[0]));yield t
    # Translate a per-row negative condition into a difference of projected entity sets.
    predicate=tree.args.get("where")
    if predicate and re.search(r"\b(never|not|no|without)\b",q):
        exclusion=tree.copy()
        where=predicate.this
        if isinstance(where,exp.NEQ):
            exclusion.set("where",exp.Where(this=exp.EQ(this=where.this.copy(),expression=where.expression.copy())))
        elif isinstance(where,exp.Not):
            exclusion.set("where",exp.Where(this=where.this.copy()))
        base=tree.copy()
        base.set("where",None)
        yield exp.Except(this=base,expression=exclusion)
        if base.args.get("joins"):
            base=base.copy();base.set("joins",None)
            yield exp.Except(this=base,expression=exclusion)
    if predicate and re.search(r'\bboth\b',q):
        where=predicate.this
        if isinstance(where,(exp.And,exp.Or)):
            a=tree.copy();a.set("where",exp.Where(this=where.this.copy()))
            b=tree.copy();b.set("where",exp.Where(this=where.expression.copy()))
            yield exp.Intersect(this=a,expression=b)
    if tree.args.get("group") and tree.args.get("order"):
        # Group by a value mentioned in the output instead of an arbitrary ID.
        group=[e.unalias() for e in tree.selects if isinstance(e.unalias(),exp.Column)]
        if group:
            t=tree.copy()
            t.set("group",exp.Group(expressions=[x.copy() for x in group]))
            yield t


def distance(result, example):
    if not result["ok"]:
        return 0
    # Counter intersects full rows including duplicate multiplicity.
    a=Counter(tuple(r) for r in result["rows"])
    b=Counter(tuple(r) for r in example["rows"])
    overlap=sum((a&b).values())/max(1,sum(b.values()))
    return overlap + 0.3/(1+abs(result["row_count"]-example["row_count"]))


def signals(tree, question):
    q = question.lower()
    tokens = words(q)
    names = [words(t.name) for t in tree.find_all(exp.Table)]
    col = [words(c.name) for c in tree.find_all(exp.Column)]
    literals = [l.name.lower().strip("%") for l in tree.find_all(exp.Literal) if l.is_string]
    joins = list(tree.find_all(exp.Join))
    unique = bool(re.search(r"distinct|different|unique|without duplicates",q))
    per = bool(re.search(r"each|every|per |grouped by|for all",q))
    top = bool(re.search(r"most|least|first|last|top|highest|lowest|largest|smallest|maximum|minimum|youngest|oldest|latest|earliest|greatest|fewest|best|worst|shortest|longest",q))
    neg = bool(re.search(r"\b(never|not|without|no)\b",q))
    has_neg = any(tree.find(k) is not None for k in (exp.NEQ,exp.Not,exp.Except))
    is_group = tree.find(exp.Group) is not None
    counts = list(tree.find_all(exp.Count))
    groups = tree.args.get("group")
    projected = {c.name.lower() for v in tree.selects for c in v.find_all(exp.Column)}
    unsupported_joins=0
    for j in joins:
        t=j.this
        if not isinstance(t,exp.Table):
            continue
        alias=t.alias_or_name.lower()
        if not any(c.table.lower()==alias and not c.find_ancestor(exp.Join) for c in tree.find_all(exp.Column)) and not words(t.name)&tokens:
            unsupported_joins+=1
    out={
        'tables':len(names), 'joins':len(joins), 'unsupported_joins':unsupported_joins,
        'tables_unmentioned':sum(not x & tokens for x in names), 'table_overlap':sum(len(x & tokens) for x in names),
        'projection_overlap':sum(len(words(c.name)&tokens) for v in tree.selects for c in v.find_all(exp.Column)),
        'distinct_req':bool(tree.args.get('distinct')) and unique, 'distinct_other':bool(tree.args.get('distinct')) and not unique,
        'count_star':sum(isinstance(c.this,exp.Star) for c in counts), 'count_col':sum(isinstance(c.this,exp.Column) for c in counts),
        'count_d_u':sum(isinstance(c.this,exp.Distinct) for c in counts)*(1 if unique else 0),
        'count_d_n':sum(isinstance(c.this,exp.Distinct) for c in counts)*(0 if unique else 1),
        'aggregate_count':len(list(tree.find_all(exp.AggFunc))), 'group_requested':is_group and per,
        'group_other':is_group and not per, 'sort_requested':bool(tree.args.get('order')) and top,
        'limit_requested':bool(tree.args.get('limit')) and top,'limit_other':bool(tree.args.get('limit')) and not top,
        'negated':has_neg and neg,'missing_negation':neg and not has_neg,
        'setop':isinstance(tree,exp.SetOperation), 'casts':len(list(tree.find_all(exp.Cast))),
        'nested':max(0,len(list(tree.find_all(exp.Select)))-1),
        'select_star':any(isinstance(e,exp.Star) for e in tree.selects),
        'groups_in_select':sum(c.name.lower() in projected for c in groups.find_all(exp.Column)) if groups else 0,
        'group_keys':len(groups.expressions) if groups else 0,
        'like':len(list(tree.find_all(exp.Like))), 'notin':len(list(tree.find_all(exp.In))) if neg else 0,
        'extra_number':sum(l.name not in q and l.name!='1' for l in tree.find_all(exp.Literal) if l.is_number),
    }
    return {k:min(5,float(v)) for k,v in out.items()}


from pathlib import Path
from functools import lru_cache

@lru_cache(maxsize=1)
def preference_weights():
    return json.loads(Path(__file__).with_name('preference.json').read_text())


@lru_cache(maxsize=8192)
def preference(sql, question):
    t=query_tree(sql)
    if t is None:
        return 0.0
    weights=preference_weights()
    return sum(weights.get(k,0)*v for k,v in signals(t,question).items())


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
        seeds = list(checked)
        seeds.sort(key=lambda sql: (checked[sql]["matches_example"], distance(checked[sql], example), quality(sql)), reverse=True)
        candidates = {}
        if not matches and "schema" in tools and "execute" not in tools and obs["remaining"] >= 3:
            probe = probe_sql(tools["schema"], question)
            if probe:
                return {"tool": "execute", "sql": probe}
        if not matches and "schema" in tools:
            for candidate, n in grounded_edits(obs, tools["schema"],tools.get("execute",{}).get("rows",[]), trees[seeds[0]]):
                t=query_tree(candidate)
                if t is not None and canonical(t) not in seen:
                    candidates[candidate]=fit(t,obs)+0.6*n-0.35

        for pos, sql in enumerate(seeds):
            tree = trees[sql]
            if tree is None:
                continue
            variants = list(additional_edits(tree, question, example))
            variants.extend(semantic_variants(tree, question, example["columns"]))
            if "schema" in tools:
                variants.extend(rejoin(tree, tools["schema"], question))
                projections = [query_tree(v) for v in edits(sql, checked[sql], example, question, tools["schema"])]
                variants.extend(projections)
                if projections and projections[0] is not None:
                    variants.extend(rejoin(projections[0], tools["schema"], question))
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
                if not matches:
                    score += 0.45 * distance(checked[sql],example) + 0.35 * shape_score(variant, question)
                candidates[rendered] = max(candidates.get(rendered, -1000), score)
        if not matches and "schema" not in tools:
            return {"tool": "schema"}
        if candidates:
            return {"tool": "check", "sql": max(candidates, key=candidates.get)}
        return {"tool": "submit", "sql": best}



def create_agent(checkpoint=None):
    return Agent(json.loads(checkpoint.read_text()) if checkpoint else {})
