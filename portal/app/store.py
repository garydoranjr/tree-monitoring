"""The portal's small key-value store: DynamoDB when hosted, SQLite locally.

Everything the site writes (users, labels made in the tool, outline edits,
queue tasks, counters) is an item with a partition key `pk` and a sort key
`sk`. Items may also carry `gsi1pk` / `gsi1sk`, a second pair of keys under
which the same item can be found (DynamoDB: the global secondary index
`gsi1`). Both back ends implement the same six calls, so the API code in
labeling.py and admin.py is the same locally and on Lambda:

    get(pk, sk)                       -> item or None
    put(item, if_absent=False)        -> False if if_absent and it exists
    query(pk, prefix=None, upto=None, after=None, index=None, limit=None)
                                      -> [items], in sort-key order
    update(pk, sk, set=None, remove=(), add=None, when=None)  -> True/False
    delete(pk, sk)
    batch_put(items)

`when` is one condition, (attribute, op, value) with op '<' or '=': the
update happens only if the stored item meets it. That is all the task leases
need. `add` increments numbers atomically (creating the item if needed).
"""
import json
import sqlite3
import threading
from decimal import Decimal


class SqliteStore:
    """A file-backed stand-in for the DynamoDB table, for local development."""

    def __init__(self, path):
        self.path = str(path)
        self.lock = threading.Lock()
        con = self._con()
        con.executescript(
            'CREATE TABLE IF NOT EXISTS items (pk TEXT, sk TEXT, gsi1pk TEXT, '
            'gsi1sk TEXT, body TEXT NOT NULL, PRIMARY KEY (pk, sk));'
            'CREATE INDEX IF NOT EXISTS items_gsi1 ON items (gsi1pk, gsi1sk);')
        con.close()

    def _con(self):
        con = sqlite3.connect(self.path, timeout=30)
        con.execute('PRAGMA journal_mode=WAL')
        return con

    @staticmethod
    def _row(item):
        return (item['pk'], item['sk'], item.get('gsi1pk'), item.get('gsi1sk'),
                json.dumps(item))

    def get(self, pk, sk):
        con = self._con()
        row = con.execute('SELECT body FROM items WHERE pk = ? AND sk = ?',
                          (pk, sk)).fetchone()
        con.close()
        return json.loads(row[0]) if row else None

    def put(self, item, if_absent=False):
        with self.lock:
            con = self._con()
            try:
                with con:
                    verb = 'INSERT' if if_absent else 'INSERT OR REPLACE'
                    con.execute(f'{verb} INTO items VALUES (?,?,?,?,?)', self._row(item))
                return True
            except sqlite3.IntegrityError:
                return False
            finally:
                con.close()

    def batch_put(self, items):
        with self.lock:
            con = self._con()
            with con:
                con.executemany('INSERT OR REPLACE INTO items VALUES (?,?,?,?,?)',
                                [self._row(i) for i in items])
            con.close()

    def query(self, pk, prefix=None, upto=None, after=None, index=None, limit=None):
        p, s = ('gsi1pk', 'gsi1sk') if index == 'gsi1' else ('pk', 'sk')
        sql, args = f'SELECT body FROM items WHERE {p} = ?', [pk]
        if prefix is not None:
            sql += f' AND {s} >= ? AND {s} < ?'
            args += [prefix, prefix + '￿']
        if upto is not None:
            sql += f' AND {s} <= ?'
            args.append(upto)
        if after is not None:
            sql += f' AND {s} > ?'
            args.append(after)
        sql += f' ORDER BY {s}'
        if limit:
            sql += f' LIMIT {int(limit)}'
        con = self._con()
        rows = con.execute(sql, args).fetchall()
        con.close()
        return [json.loads(r[0]) for r in rows]

    def update(self, pk, sk, set=None, remove=(), add=None, when=None):
        with self.lock:
            con = self._con()
            try:
                with con:
                    row = con.execute('SELECT body FROM items WHERE pk = ? AND sk = ?',
                                      (pk, sk)).fetchone()
                    item = json.loads(row[0]) if row else None
                    if when is not None:
                        attr, op, value = when
                        have = None if item is None else item.get(attr)
                        if have is None or not (have < value if op == '<' else have == value):
                            return False
                    if item is None:
                        item = {'pk': pk, 'sk': sk}
                    item.update(set or {})
                    for k in remove:
                        item.pop(k, None)
                    for k, n in (add or {}).items():
                        item[k] = item.get(k, 0) + n
                    con.execute('INSERT OR REPLACE INTO items VALUES (?,?,?,?,?)',
                                self._row(item))
                return True
            finally:
                con.close()

    def delete(self, pk, sk):
        with self.lock:
            con = self._con()
            with con:
                con.execute('DELETE FROM items WHERE pk = ? AND sk = ?', (pk, sk))
            con.close()


def _plain(value):
    """DynamoDB numbers come back as Decimal; the API speaks int and float."""
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def _dynamo(value):
    """Floats must be Decimal on the way in; None and '' attributes are kept."""
    if isinstance(value, float):
        return Decimal(repr(value))
    if isinstance(value, dict):
        return {k: _dynamo(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_dynamo(v) for v in value]
    return value


class DynamoStore:
    def __init__(self, table_name, region=None):
        import boto3
        self.table = boto3.resource('dynamodb', region_name=region).Table(table_name)

    def get(self, pk, sk):
        item = self.table.get_item(Key={'pk': pk, 'sk': sk}, ConsistentRead=True).get('Item')
        return _plain(item) if item else None

    def put(self, item, if_absent=False):
        kw = {'ConditionExpression': 'attribute_not_exists(pk)'} if if_absent else {}
        try:
            self.table.put_item(Item=_dynamo(item), **kw)
            return True
        except self.table.meta.client.exceptions.ConditionalCheckFailedException:
            return False

    def batch_put(self, items):
        with self.table.batch_writer() as batch:
            for item in items:
                batch.put_item(Item=_dynamo(item))

    def query(self, pk, prefix=None, upto=None, after=None, index=None, limit=None):
        from boto3.dynamodb.conditions import Key
        p, s = ('gsi1pk', 'gsi1sk') if index == 'gsi1' else ('pk', 'sk')
        cond = Key(p).eq(pk)
        if prefix is not None and upto is not None:
            cond &= Key(s).between(prefix, upto)
        elif prefix is not None:
            cond &= Key(s).begins_with(prefix)
        elif upto is not None:
            cond &= Key(s).lte(upto)
        elif after is not None:
            cond &= Key(s).gt(after)
        kw = {'KeyConditionExpression': cond}
        if index:
            kw['IndexName'] = index
        else:
            kw['ConsistentRead'] = True
        out = []
        while True:
            if limit:
                kw['Limit'] = limit - len(out)
            page = self.table.query(**kw)
            out += page['Items']
            if 'LastEvaluatedKey' not in page or (limit and len(out) >= limit):
                break
            kw['ExclusiveStartKey'] = page['LastEvaluatedKey']
        return _plain(out)

    def update(self, pk, sk, set=None, remove=(), add=None, when=None):
        names, values, parts = {}, {}, []
        if set:
            parts.append('SET ' + ', '.join(f'#s{i} = :s{i}' for i in range(len(set))))
            for i, (k, v) in enumerate(set.items()):
                names[f'#s{i}'], values[f':s{i}'] = k, _dynamo(v)
        if remove:
            parts.append('REMOVE ' + ', '.join(f'#r{i}' for i in range(len(remove))))
            names.update({f'#r{i}': k for i, k in enumerate(remove)})
        if add:
            parts.append('ADD ' + ', '.join(f'#a{i} :a{i}' for i in range(len(add))))
            for i, (k, v) in enumerate(add.items()):
                names[f'#a{i}'], values[f':a{i}'] = k, _dynamo(v)
        kw = {'Key': {'pk': pk, 'sk': sk}, 'UpdateExpression': ' '.join(parts),
              'ExpressionAttributeNames': names}
        if when is not None:
            attr, op, value = when
            names['#w'], values[':w'] = attr, _dynamo(value)
            kw['ConditionExpression'] = f'#w {op} :w'
        if values:
            kw['ExpressionAttributeValues'] = values
        try:
            self.table.update_item(**kw)
            return True
        except self.table.meta.client.exceptions.ConditionalCheckFailedException:
            return False

    def delete(self, pk, sk):
        self.table.delete_item(Key={'pk': pk, 'sk': sk})
