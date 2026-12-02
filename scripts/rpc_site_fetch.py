#!/usr/bin/env python
"""Select and download PlanetScope scenes for a study site of the RPC-correction pipeline.

For a site of config/rpc_sites.yml:

  select   search the catalog and write <site>/items.json (item metadata of the selection):
           every clear scene whose footprint contains all the site's named points, so that each
           scene shows the whole site in one frame.
  order    place two orders for the selection and download them: the basic (level 1B) scenes with
           RPC, XML and udm2 (bundle basic_analytic_udm2, whole frames) into <site>/basic, and
           Planet's orthorectified scenes clipped to the site bounds (bundle analytic_udm2) into
           <site>/ortho. Order ids are kept in <site>/orders.json so that a rerun resumes.

Data go to <data root>/rpc_sites/<site>/. Needs PL_API_KEY in the environment.
"""
import asyncio
import json
from datetime import datetime
from pathlib import Path

import click
import yaml
from shapely.geometry import MultiPoint, Point, box, mapping, shape

import util

REPO = Path(__file__).resolve().parent.parent
SITES_YML = REPO / 'config' / 'rpc_sites.yml'
ROOT = util.data_root() / 'rpc_sites'
ORDER_LIMIT = 100
BUNDLES = {'basic': 'basic_analytic_udm2', 'ortho': 'analytic_udm2'}


def load_site(site):
    cfg = yaml.safe_load(SITES_YML.read_text())[site]
    cfg['dir'] = ROOT / site
    return cfg


def as_datetime(d):
    return datetime(d.year, d.month, d.day)


async def search(cfg):
    from planet import Auth, Session, data_filter
    hull = MultiPoint([Point(*p) for p in cfg['points'].values()]).convex_hull
    f = data_filter.and_filter([
        data_filter.permission_filter(),
        data_filter.date_range_filter('acquired', gte=as_datetime(cfg['start']), lt=as_datetime(cfg['end'])),
        data_filter.geometry_filter(mapping(hull)),
        data_filter.range_filter('cloud_cover', lte=cfg['max_cloud_cover']),
        data_filter.asset_filter(['basic_analytic_4b']),
        data_filter.string_in_filter('quality_category', ['standard']),
        data_filter.string_in_filter('publishing_stage', ['finalized']),
    ])
    async with Session(auth=Auth.from_env()) as s:
        return [i async for i in s.client('data').search(['PSScene'], f, limit=0)]


@click.group()
def cli():
    pass


@cli.command()
@click.argument('site')
def select(site):
    cfg = load_site(site)
    items = asyncio.run(search(cfg))
    pts = [Point(*p) for p in cfg['points'].values()]
    out = [i for i in items if i['properties'].get('ground_control')
           and all(shape(i['geometry']).contains(p) for p in pts)]
    out.sort(key=lambda i: i['properties']['acquired'])
    cfg['dir'].mkdir(parents=True, exist_ok=True)
    (cfg['dir'] / 'items.json').write_text(json.dumps(out))
    click.echo(f'{len(items)} items found, {len(out)} contain all of ' + ', '.join(cfg['points']))
    for key in ('instrument',):
        vals = [i['properties'][key] for i in out]
        click.echo(f'  {key}: ' + ', '.join(f'{v} {vals.count(v)}' for v in sorted(set(vals))))
    years = [i['properties']['acquired'][:4] for i in out]
    click.echo('  year: ' + ', '.join(f'{v} {years.count(v)}' for v in sorted(set(years))))


async def run_order(cfg, kind, ids, k, orders):
    from planet import Auth, Session, order_request
    name = f"rpc_site_{cfg['dir'].name}_{kind}_{k:02d}"
    tools = [order_request.clip_tool(aoi=mapping(box(*cfg['bounds'])))] if kind == 'ortho' else []
    request = order_request.build_request(
        name=name, tools=tools,
        products=[order_request.product(item_ids=ids, product_bundle=BUNDLES[kind], item_type='PSScene')])
    async with Session(auth=Auth.from_env()) as s:
        client = s.client('orders')
        if name not in orders:
            orders[name] = (await client.create_order(request))['id']
            (cfg['dir'] / 'orders.json').write_text(json.dumps(orders, indent=1))
        click.echo(f'{name}: order {orders[name]}, {len(ids)} items; waiting')
        await client.wait(orders[name], max_attempts=0, delay=30)
        await client.download_order(orders[name], directory=cfg['dir'] / kind, progress_bar=False, overwrite=False)
        click.echo(f'{name}: downloaded')


@cli.command()
@click.argument('site')
@click.option('--kind', type=click.Choice(['basic', 'ortho', 'both']), default='both')
def order(site, kind):
    cfg = load_site(site)
    ids = [i['id'] for i in json.loads((cfg['dir'] / 'items.json').read_text())]
    path = cfg['dir'] / 'orders.json'
    orders = json.loads(path.read_text()) if path.exists() else {}

    async def main():
        jobs = []
        for kd in (['basic', 'ortho'] if kind == 'both' else [kind]):
            (cfg['dir'] / kd).mkdir(parents=True, exist_ok=True)
            for k, a in enumerate(range(0, len(ids), ORDER_LIMIT), 1):
                jobs.append(run_order(cfg, kd, ids[a:a + ORDER_LIMIT], k, orders))
        res = await asyncio.gather(*jobs, return_exceptions=True)
        for r in res:
            if isinstance(r, Exception):
                click.echo(f'FAILED: {r!r}')

    asyncio.run(main())


if __name__ == '__main__':
    cli()
