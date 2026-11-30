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


def relation_score(tree, schema, question):
    """Check equijoin column pairs against declared foreign keys, in local scopes."""
    keys = set()
    for t in schema:
        for f in t["foreign_keys"]:
            a=(t["name"].lower(),f["from"].lower())
            b=(f["table"].lower(),str(f["to"]).lower())
            keys.add((a,b));keys.add((b,a))
    value=0.0
    for select in tree.find_all(exp.Select):
        aliases={t.alias_or_name.lower():t.name.lower() for t in select.find_all(exp.Table)
                 if t.find_ancestor(exp.Select) is select}
        used={c.table.lower() for c in select.find_all(exp.Column)
              if c.table and not c.find_ancestor(exp.Join)}
        for join in select.args.get("joins",[]):
            t=join.this
            if not isinstance(t,exp.Table):
                continue
            if t.alias_or_name.lower() not in used and not words(t.name)&words(question):
                value-=0.25
            on=join.args.get("on")
            if not isinstance(on,exp.EQ) or not all(isinstance(x,exp.Column) for x in [on.this,on.expression]):
                continue
            a,b=on.this,on.expression
            a=(aliases.get(a.table.lower()),a.name.lower())
            b=(aliases.get(b.table.lower()),b.name.lower())
            if a[0] and b[0] and (a,b) not in keys and a[1]!=b[1]:
                value-=2.3
    return value


def alternate_literals(tree, question):
    for i,item in enumerate(tree.find_all(exp.Like)):
        p=item.expression
        if not isinstance(p,exp.Literal) or not p.is_string:
            continue
        stem=p.name.strip("%")
        if stem and stem.lower() in question.lower() and not re.search("contain|start|end with|begin|includ",question,re.I):
            t=tree.copy();node=list(t.find_all(exp.Like))[i];node.replace(exp.EQ(this=node.this.copy(),expression=exp.Literal.string(stem)))
            yield t
    for i,item in enumerate(tree.find_all(exp.EQ)):
        p=item.expression
        if not isinstance(p,exp.Literal) or not p.is_string or not isinstance(item.this,exp.Column):
            continue
        pattern=re.search(r"\b(starts?|begins?|ends?|contains?|including)\b",question,re.I)
        if pattern:
            token=pattern[1].lower()
            value=p.name+"%" if token.startswith(("start","begin")) else "%"+p.name if token.startswith("end") else "%"+p.name+"%"
            t=tree.copy();node=list(t.find_all(exp.EQ))[i];node.replace(exp.Like(this=node.this.copy(),expression=exp.Literal.string(value)))
            yield t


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


def name_words(name):
    name=re.sub(r"([a-z])([A-Z])",r"\1 \2",name).lower()
    return {x.rstrip("s") for x in re.findall(r"[a-z]+",name) if x not in ("id","of","the","code")}


def predicate_words(tree, question, schema):
    """Measure agreement between a comparison column and words near its literal."""
    tables={t["name"].lower():t for t in schema}
    aliases={t.alias_or_name.lower():t.name.lower() for t in tree.find_all(exp.Table)}
    score=0.0
    for compare in tree.find_all(exp.Binary):
        col=compare.this;literal=compare.expression
        if not isinstance(col,exp.Column) or not isinstance(literal,exp.Literal):
            continue
        value=literal.name.strip("%").lower()
        if not value or value not in question.lower():
            continue
        before,_,after=question.lower().partition(value)
        local=name_words(" ".join(before.split()[-6:]+after.split()[:2]))
        table=aliases.get(col.table.lower(),"")
        if not table:
            possible=[n for n in aliases.values() if n in tables and any(c["name"].lower()==col.name.lower() for c in tables[n]["columns"])]
            if len(possible)==1:
                table=possible[0]
        names=name_words(col.name)
        score+=min(1.0,0.60*len(names&local)+0.40*len(name_words(table)&local))
        if literal.is_string and names&{"name","title"} and name_words(table)&local:
            score+=0.45
    return score


def predicate_repairs(tree, question, schema):
    if not isinstance(tree,exp.Select) or len(list(tree.find_all(exp.Select)))!=1:
        return
    tables={t["name"].lower():t for t in schema}
    aliases={t.name.lower():t.alias_or_name for t in tree.find_all(exp.Table)}
    for i,node in enumerate(tree.find_all(exp.Binary)):
        c=node.this
        value=node.expression
        if not isinstance(c,exp.Column) or not isinstance(value,exp.Literal):
            continue
        if not node.find_ancestor(exp.Where) or not value.is_string or value.name.lower() not in question.lower():
            continue
        options=[]
        for t,data in tables.items():
            for field in data["columns"]:
                if field["pk"] or not re.search("text|char|clob",field["type"],re.I):
                    continue
                local=name_words(question.lower().partition(value.name.lower())[0][-65:])
                label=name_words(field["name"])
                relevance=len(local&label)+len(local&name_words(t))
                if label&{"name","title"} and local&name_words(t):
                    relevance+=1
                if relevance:
                    options.append((relevance,t,field["name"]))
        for _,table,column in sorted(options,key=lambda x:-x[0])[:4]:
            edited=tree.copy()
            comp=list(edited.find_all(exp.Binary))[i]
            comp.set("this",exp.column(column,table=aliases.get(table,table),quoted=True))
            if table not in aliases:
                edited=edited.join(exp.Table(this=exp.to_identifier(table,quoted=True)))
            yield from rejoin(edited,schema,question)


def conditional_group(tree, question):
    q=question.lower()
    if not isinstance(tree,exp.Select) or not tree.args.get("group"):
        return
    if not re.search("than (the )?average|above average|below average",q):
        return
    cols=[e for e in tree.find_all(exp.Column) if re.search("age|price|amount|score|salary|size|weight|height",e.name,re.I)]
    if not cols and re.search("older|younger",q):
        cols=[exp.column("age")]
    if not cols or not tree.args.get("from"):
        return
    c=cols[0].copy()
    sub=exp.select(exp.Avg(this=c.copy())).from_(tree.args["from"].this.copy()).subquery()
    op=exp.LT if re.search("below|less|younger|lower",q) else exp.GT
    yield tree.where(op(this=c,expression=sub))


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
        def alignment(tree):
            score = fit(tree, obs)
            if "schema" in tools:
                score += relation_score(tree, tools["schema"], question)
                score += predicate_words(tree, question, tools["schema"])
            return score
        def quality(sql):
            tree = trees.get(sql)
            return alignment(tree) + (0.22 if sql in hints else 0) if tree is not None else -100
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
        for pos, sql in enumerate(seeds):
            tree = trees[sql]
            if tree is None:
                continue
            variants = list(additional_edits(tree, question, example))
            variants.extend(alternate_literals(tree, question))
            variants.extend(semantic_variants(tree, question, example["columns"]))
            if "schema" in tools:
                variants.extend(rejoin(tree, tools["schema"], question))
                variants.extend(predicate_repairs(tree, question, tools["schema"]))
                projections = [query_tree(v) for v in edits(sql, checked[sql], example, question, tools["schema"])]
                for proj in projections[:1]:
                    if proj is not None:
                        variants.extend(conditional_group(proj, question))
                variants.extend(query_tree(v) for v in edits(sql, checked[sql], example, question, tools["schema"]))
            for variant in variants:
                if variant is None:
                    continue
                key = canonical(variant)
                rendered = variant.sql(dialect="sqlite")
                if key in seen or len(rendered.encode()) > 16000:
                    continue
                # Evidence for the parent matters when new SQL differs by a single edit.
                score = alignment(variant) + (0.22 if sql in hints else 0) - pos * 0.015
                if matches and (not checked[sql]["matches_example"] or score <= quality(best) + 0.05):
                    continue
                candidates[rendered] = max(candidates.get(rendered, -1000), score)
        uncertain = (example["row_count"] == 0 or
                     (example["row_count"] == 1 and example["rows"] and example["rows"][0] in ([0], [None])))
        if (not matches or uncertain) and "schema" not in tools:
            return {"tool": "schema"}
        if candidates:
            return {"tool": "check", "sql": max(candidates, key=candidates.get)}
        return {"tool": "submit", "sql": best}



def create_agent(checkpoint=None):
    return Agent(json.loads(checkpoint.read_text()) if checkpoint else {})
