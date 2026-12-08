"""
Tokopedia growth & unit-economics case study: data simulator.

All data produced here is SIMULATED for a portfolio case study. It is not
Tokopedia's data and is not affiliated with Tokopedia, GoTo or TikTok.
The simulator is seeded, so every run produces exactly the same files.

Usage (Colab or local):
    from tokopedia_simulator import simulate
    paths = simulate('data')          # ~200k users, ~1.5M orders
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

START, END = pd.Timestamp('2024-01-01'), pd.Timestamp('2025-12-31')
MONTHS = pd.period_range('2024-01', '2025-12', freq='M')

CHANNELS = ['Organic', 'Paid search', 'Social ads', 'Affiliate', 'Referral voucher']
SHARE_2024 = [0.34, 0.18, 0.22, 0.12, 0.14]
SHARE_2025 = [0.28, 0.16, 0.27, 0.11, 0.18]  # 2025 leaned harder on social ads and referral vouchers
P0 = np.array([0.62, 0.66, 0.55, 0.60, 0.80])      # chance of ordering in a month, month 0
DECAY = np.array([0.955, 0.950, 0.885, 0.935, 0.80])
FLOOR = np.array([0.30, 0.29, 0.12, 0.22, 0.07])
AOV_MULT = np.array([1.00, 1.30, 0.80, 1.05, 0.72])
VOUCHER_RATE = np.array([0.08, 0.08, 0.20, 0.12, 0.45])
CAC = np.array([9_000, 50_000, 30_000, 26_000, 38_000])

TIERS = ['Tier 1', 'Tier 2', 'Tier 3']
TIER_P = [0.48, 0.32, 0.20]
SHIP_BASE = np.array([11_000, 15_000, 22_000])
DEVICES = ['Android', 'iOS', 'Web']
DEVICE_P = [0.71, 0.19, 0.10]

CATEGORIES = ['Electronics', 'Fashion', 'Beauty', 'Home & Living', 'Groceries', 'Mother & Baby', 'Hobbies']
CAT_P = [0.13, 0.22, 0.15, 0.14, 0.20, 0.08, 0.08]
CAT_MEDIAN = np.array([420_000, 115_000, 92_000, 135_000, 58_000, 120_000, 150_000])
CAT_SIGMA = np.array([0.85, 0.62, 0.55, 0.70, 0.55, 0.60, 0.75])
SELLERS = ['Official Store', 'Power Merchant', 'Regular']
SELLER_P = [0.27, 0.41, 0.32]
PAYMENTS = ['E-wallet', 'Bank transfer (VA)', 'Paylater', 'Card', 'COD']
PAY_P = [0.46, 0.22, 0.13, 0.06, 0.13]
PAY_P_TIER3 = [0.33, 0.20, 0.12, 0.03, 0.32]

ANDROID_INCIDENT = (pd.Timestamp('2025-05-08'), pd.Timestamp('2025-06-24'))  # payment step broke on Android


def _day_weights(days: pd.DatetimeIndex) -> np.ndarray:
    """Relative order volume per day: payday, twin dates (9.9, 10.10, 11.11, 12.12), Ramadan."""
    w = np.ones(len(days))
    w[np.isin(days.day, [25, 26, 27, 28])] *= 1.12
    twin = (days.month == days.day) & np.isin(days.month, [9, 10, 11, 12])
    w[twin] *= 2.6
    w[(days.month == 12) & (days.day >= 10) & (days.day <= 13)] *= 1.35
    ram = ((days >= '2024-03-11') & (days <= '2024-04-09')) | ((days >= '2025-03-01') & (days <= '2025-03-30'))
    w[ram] *= 1.28
    return w


def simulate(out: str = 'data', n_users: int = 200_000, n_ab: int = 400_000, seed: int = 20251231) -> dict:
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    nm = len(MONTHS)

    # ── users: a base that signed up in 2022–2023, then the 2024–2025 sign-ups ──
    mi = np.arange(nm)
    allm = pd.period_range('2022-01', '2025-12', freq='M')        # index 24 = Jan 2024
    n_old = int(n_users * 0.34)
    w_new = (1 + 0.03 * mi) * np.where(np.isin([m.month for m in MONTHS], [3, 11, 12]), 1.25, 1.0)
    w_old = np.linspace(0.6, 1.0, 24)
    u_m = np.concatenate([rng.choice(24, n_old, p=w_old / w_old.sum()) - 24,
                          rng.choice(nm, n_users - n_old, p=w_new / w_new.sum())])   # month index, 0 = Jan 2024
    dim = np.array([m.days_in_month for m in allm])
    u_day = (rng.random(n_users) * dim[u_m + 24]).astype(int) + 1
    month_start = np.array([m.start_time for m in allm], dtype='datetime64[ns]')
    signup = month_start[u_m + 24] + (u_day - 1).astype('timedelta64[D]')
    is25 = u_m >= 12
    ch = np.where(is25, rng.choice(5, n_users, p=SHARE_2025), rng.choice(5, n_users, p=SHARE_2024))
    tier = rng.choice(3, n_users, p=TIER_P)
    dev = rng.choice(3, n_users, p=DEVICE_P)
    order = np.argsort(signup, kind='stable')
    signup, u_m, u_day, ch, tier, dev = signup[order], u_m[order], u_day[order], ch[order], tier[order], dev[order]
    user_ids = np.char.add('U', np.char.zfill(np.arange(1, n_users + 1).astype(str), 6))
    users = pd.DataFrame({
        'user_id': user_ids,
        'signup_date': pd.to_datetime(signup),
        'acquisition_channel': np.array(CHANNELS)[ch],
        'city_tier': np.array(TIERS)[tier],
        'device': np.array(DEVICES)[dev],
    })

    # ── which user orders in which month, and how often ──
    taste = rng.lognormal(0, 0.35, n_users)
    k = mi[None, :] - u_m[:, None]                         # months since signup
    p = np.maximum(FLOOR[ch][:, None], P0[ch][:, None] * DECAY[ch][:, None] ** np.clip(k, 0, None))
    p = p * np.minimum(1.6, taste)[:, None]
    p = np.where(k == 0, np.minimum(0.97, p * 1.25), p)
    p = np.minimum(p, 0.95)
    active = (k >= 0) & (rng.random(p.shape) < p)
    ui, mo = np.nonzero(active)
    per = 1 + rng.poisson(0.55 * taste[ui])
    ui, mo = np.repeat(ui, per), np.repeat(mo, per)
    first = mo == u_m[ui]

    # ── the day of each order, weighted by the calendar, never before signup ──
    day = np.empty(len(ui), dtype='datetime64[ns]')
    for m in range(nm):
        days = pd.date_range(MONTHS[m].start_time, MONTHS[m].end_time.normalize(), freq='D')
        cdf = np.cumsum(_day_weights(days))
        cdf = cdf / cdf[-1]
        sel = np.nonzero(mo == m)[0]
        before = np.concatenate([[0.0], cdf])  # share of the month's weight before each day
        lo = np.where(first[sel], before[np.minimum(u_day[ui[sel]] - 1, len(days) - 1)], 0.0)
        u = lo + rng.random(len(sel)) * (1 - lo)
        idx = np.minimum(np.searchsorted(cdf, u), len(days) - 1)
        day[sel] = days.values[idx]
    d = pd.DatetimeIndex(day)

    # Android payment incident: one in five Android checkouts failed
    lost = (dev[ui] == 0) & (d >= ANDROID_INCIDENT[0]) & (d <= ANDROID_INCIDENT[1]) & (rng.random(len(ui)) < 0.20)
    keep = ~lost
    ui, mo, first, d = ui[keep], mo[keep], first[keep], d[keep]
    n = len(ui)
    c_u, t_u = ch[ui], tier[ui]

    cat = rng.choice(7, n, p=CAT_P)
    gmv = rng.lognormal(np.log(CAT_MEDIAN[cat] * AOV_MULT[c_u]), CAT_SIGMA[cat])
    small = (d.year == 2025) & np.isin(cat, [1, 2, 4]) & (rng.random(n) < 0.22)  # 2025 promos chased small baskets
    gmv = np.where(small, gmv * 0.55, gmv)
    gmv = np.clip(np.round(gmv, -2), 8_000, 25_000_000)

    ship = SHIP_BASE[t_u] * rng.lognormal(0, 0.18, n) * np.where(np.isin(cat, [0, 3]), 1.35, 1.0)
    ship = np.round(ship, -2)
    free = gmv >= 50_000
    ship_buyer = np.where(free, np.maximum(0, ship - 10_000), ship)  # free shipping covers up to Rp10,000

    big_day = _day_weights(d) > 2
    vr = VOUCHER_RATE[c_u] * np.where(first, 1.6, 1.0) * np.where(big_day, 1.5, 1.0)
    gets = rng.random(n) < np.minimum(0.9, vr)
    ref_first = (c_u == 4) & first
    voucher = np.where(ref_first, np.minimum(0.15 * gmv, 30_000), np.minimum(0.10 * gmv, 25_000))
    voucher = np.where(gets, np.round(voucher, -2), 0.0)

    pay = np.where(t_u == 2, rng.choice(5, n, p=PAY_P_TIER3), rng.choice(5, n, p=PAY_P))
    seller = rng.choice(3, n, p=SELLER_P)
    ret_p = np.where(pay == 4, 0.085, 0.03) * np.where(cat == 1, 1.4, 1.0)
    returned = (rng.random(n) < ret_p).astype(np.int8)

    o = np.argsort(d.values, kind='stable')
    orders = pd.DataFrame({
        'order_id': np.char.add('O', np.char.zfill(np.arange(1, n + 1).astype(str), 7)),
        'user_id': user_ids[ui[o]],
        'order_date': d.values[o],
        'category': np.array(CATEGORIES)[cat[o]],
        'seller_type': np.array(SELLERS)[seller[o]],
        'payment_method': np.array(PAYMENTS, dtype=object)[pay[o]],
        'gmv': gmv[o],
        'voucher': voucher[o],
        'shipping_cost': ship[o],
        'shipping_paid_by_buyer': ship_buyer[o],
        'free_shipping': free[o].astype(np.int8),
        'returned': returned[o],
    })

    # a few honest data problems, the kind a real export has
    dup = orders.sample(frac=0.0004, random_state=7)
    orders = pd.concat([orders, dup]).sort_values('order_date', kind='stable').reset_index(drop=True)
    neg = orders.sample(frac=0.0002, random_state=11).index
    orders.loc[neg, 'gmv'] = -orders.loc[neg, 'gmv']           # refunds booked as negative sales
    miss = orders.sample(frac=0.0003, random_state=13).index
    orders.loc[miss, 'payment_method'] = np.nan

    # ── marketing spend: what each new buyer cost, by channel and month ──
    clean = orders[orders.gmv > 0].drop_duplicates('order_id')
    first_order = clean.groupby('user_id').order_date.min()
    nb = users[users.signup_date >= START].set_index('user_id').join(first_order, how='inner')
    nb['month'] = nb.order_date.dt.to_period('M')
    cnt = nb.groupby(['month', 'acquisition_channel']).size().unstack(fill_value=0).reindex(index=MONTHS, columns=CHANNELS, fill_value=0)
    spend = []
    for m in MONTHS:
        for j, c in enumerate(CHANNELS):
            dearer = 1.12 if (m.year == 2025 and c in ('Social ads', 'Paid search')) else 1.0  # ad auctions got dearer
            spend.append((str(m), c, round(cnt.loc[m, c] * CAC[j] * dearer * rng.lognormal(0, 0.08), -3)))
    mkt = pd.DataFrame(spend, columns=['month', 'channel', 'spend'])

    # ── daily funnel by device, worked back from paid orders ──
    paid = clean[['order_date', 'user_id']].merge(users[['user_id', 'device']], on='user_id')
    pdv = paid.groupby([paid.order_date.dt.normalize(), 'device']).size().rename('paid_orders').reset_index()
    rates = {'Android': [0.62, 0.71, 0.22, 0.55, 0.66], 'iOS': [0.64, 0.73, 0.24, 0.58, 0.79], 'Web': [0.58, 0.69, 0.18, 0.52, 0.72]}
    R = np.array([rates[x] for x in pdv.device])
    inc = (pdv.device == 'Android') & (pdv.order_date >= ANDROID_INCIDENT[0]) & (pdv.order_date <= ANDROID_INCIDENT[1])
    R[inc.to_numpy(), 4] *= 0.80
    jit = rng.lognormal(0, 0.03, R.shape)
    R = R * jit
    co = pdv.paid_orders / R[:, 4]
    cart = co / R[:, 3]
    view = cart / R[:, 2]
    search = view / R[:, 1]
    sess = search / R[:, 0]
    funnel = pd.DataFrame({'date': pdv.order_date, 'device': pdv.device, 'sessions': sess.round().astype(int), 'searched': search.round().astype(int),
                           'viewed_product': view.round().astype(int), 'added_to_cart': cart.round().astype(int),
                           'started_checkout': co.round().astype(int), 'paid_orders': pdv.paid_orders})

    # ── A/B test, 6–19 Oct 2025: free shipping from Rp50,000 (control) vs from Rp75,000 (treatment) ──
    ab_tier = rng.choice(3, n_ab, p=TIER_P)
    variant = rng.choice(2, n_ab)
    base = np.array([0.104, 0.097, 0.088])[ab_tier]
    lift = np.where(variant == 1, np.array([-0.0015, -0.003, -0.0125])[ab_tier], 0)
    conv = rng.random(n_ab) < base + lift
    n_ord = np.where(conv, 1 + rng.poisson(0.25, n_ab), 0)
    aov = np.where(variant == 1, rng.lognormal(np.log(104_000), 0.62, n_ab), rng.lognormal(np.log(93_000), 0.64, n_ab))
    ab_gmv = np.round(np.where(conv, aov * n_ord, 0), -2)
    share_free = np.where(variant == 1, 0.52, 0.78)
    subsidy = np.round(np.where(conv, np.minimum(SHIP_BASE[ab_tier] + 500, 10_000) * share_free * n_ord * rng.lognormal(0, 0.15, n_ab), 0), -2)
    ab = pd.DataFrame({
        'user_id': np.char.add('X', np.char.zfill(np.arange(1, n_ab + 1).astype(str), 6)),
        'variant': np.where(variant == 1, 'treatment', 'control'),
        'city_tier': np.array(TIERS)[ab_tier],
        'device': np.array(DEVICES)[rng.choice(3, n_ab, p=DEVICE_P)],
        'sessions': 1 + rng.poisson(2.3, n_ab),
        'converted': conv.astype(np.int8),
        'orders': n_ord,
        'gmv': ab_gmv,
        'shipping_subsidy': subsidy,
        'take_revenue': np.round(ab_gmv * 0.062 + 1_000 * n_ord, -2),
    })

    paths = {
        'users': f'{out}/users.csv', 'orders': f'{out}/orders.csv', 'marketing_spend': f'{out}/marketing_spend.csv',
        'funnel_daily': f'{out}/funnel_daily.csv', 'ab_test': f'{out}/ab_test_free_shipping.csv',
    }
    users.to_csv(paths['users'], index=False)
    orders.to_csv(paths['orders'], index=False, date_format='%Y-%m-%d')
    mkt.to_csv(paths['marketing_spend'], index=False)
    funnel.to_csv(paths['funnel_daily'], index=False, date_format='%Y-%m-%d')
    ab.to_csv(paths['ab_test'], index=False)
    return paths


if __name__ == '__main__':
    import sys, time
    t = time.time()
    p = simulate(sys.argv[1] if len(sys.argv) > 1 else 'data')
    for k, v in p.items():
        print(f'{k:16s} {os.path.getsize(v) / 1e6:7.1f} MB  {v}')
    print(f'done in {time.time() - t:.1f}s')
