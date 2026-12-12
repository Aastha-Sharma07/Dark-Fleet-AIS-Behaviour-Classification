"""Dark Fleet feature builder. build_features(pings_df, region) -> per-ship DataFrame."""
import numpy as np, pandas as pd
from matplotlib.path import Path
from scipy.spatial import cKDTree

D = '.'
R = 6371.0
def load_tables():
    T = {}
    T['vessels'] = pd.read_csv(f'{D}/vessels.csv').set_index('ship_id')
    T['rh'] = pd.read_csv(f'{D}/registry_history.csv')
    T['pc'] = pd.read_csv(f'{D}/port_calls.csv')
    T['lic'] = pd.read_csv(f'{D}/licences.csv')
    T['ports'] = pd.read_csv(f'{D}/ports.csv')
    T['zones'] = pd.read_csv(f'{D}/protected_zones.csv')
    T['sectors'] = pd.read_csv(f'{D}/sectors.csv')
    return T

def epoch_s(x):
    return pd.to_datetime(x).astype('datetime64[s]').astype('int64').astype(np.float64)

def cdiff(a, b):                       # smallest absolute circular difference in degrees
    d = np.abs(a - b) % 360
    return np.where(d > 180, 360 - d, d)

def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))

def bearing(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2); dl = np.radians(lon2 - lon1)
    y = np.sin(dl) * np.cos(p2); x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.degrees(np.arctan2(y, x)) + 360) % 360

def build_features(p, region, T, verbose=True):
    log = print if verbose else (lambda *a, **k: None)
    p = p.drop_duplicates(['ship_id', 'ts']).sort_values(['ship_id', 'ts']).reset_index(drop=True)
    sid = p.ship_id.values
    codes, ships = pd.factorize(sid)
    p['c'] = codes
    n = len(p)
    first = np.r_[True, codes[1:] != codes[:-1]]                 # first ping of each ship
    ts = p.ts.values.astype(np.float64); lat = p.lat.values; lon = p.lon.values
    sog = p.sog.values; cog = p.cog.values
    dt = np.r_[np.nan, np.diff(ts)]; dt[first] = np.nan
    dist = np.r_[np.nan, hav(lat[:-1], lon[:-1], lat[1:], lon[1:])]; dist[first] = np.nan
    imp = dist / np.maximum(dt, 1) * 3600 / 1.852                  # implied speed in knots
    p['dt'] = dt / 60; p['dist'] = dist; p['imp'] = imp
    p['imp_ratio'] = imp / (sog + 1.0)
    dcog = np.r_[np.nan, cdiff(cog[1:], cog[:-1])]; dcog[first] = np.nan
    p['dcog'] = dcog; p['turn_rate'] = dcog / np.maximum(dt / 60, 0.5)
    sc = np.r_[np.nan, np.sin(np.radians(cog[1:] - cog[:-1]))]; sc[first] = np.nan
    p['sdcog'] = np.degrees(np.arcsin(np.clip(sc, -1, 1)))         # signed turn (approx.)
    hd = p.heading.values.astype(float); hd[hd >= 360] = np.nan
    p['hdg_diff'] = cdiff(hd, cog)
    rot = p.rot.values.astype(float); rot[rot <= -128] = np.nan; p['rot_abs'] = np.abs(rot)
    p['dsog'] = np.r_[np.nan, np.abs(np.diff(sog))]; p.loc[first, 'dsog'] = np.nan
    ns = p.nav_status.values
    for k in [0, 1, 2, 5, 7, 8, 15]: p[f'ns{k}'] = (ns == k).astype(np.float32)
    p['sat'] = (p.receiver.values == 'S').astype(np.float32)
    p['clsB'] = (p.ais_class.values == 'B').astype(np.float32)
    p['mt3'] = (p.msg_type.values == 3).astype(np.float32)
    for lo, hi, nm in [(0, .5, 'a'), (.5, 1.5, 'b'), (1.5, 3, 'c'), (3, 5, 'd'), (5, 8, 'e'), (8, 11, 'f'), (11, 99, 'g')]:
        p[f'sb_{nm}'] = ((sog >= lo) & (sog < hi)).astype(np.float32)
    p['st_anchor_mis'] = ((ns == 1) & (sog > 1)).astype(np.float32)
    p['st_fish_slow'] = ((ns == 7) & (sog < 1)).astype(np.float32)
    p['st_uw_still'] = ((ns == 0) & (sog < 0.5)).astype(np.float32)
    p['still_nostatus'] = ((sog < 0.5) & (ns != 1) & (ns != 5) & (ns != 2)).astype(np.float32)
    p['jump40'] = (imp > 40).astype(np.float32); p['jump100'] = (imp > 100).astype(np.float32)
    p['gap1h'] = (dt > 3600).astype(np.float32); p['gap2h'] = (dt > 7200).astype(np.float32); p['gap4h'] = (dt > 14400).astype(np.float32)
    # terrestrial reception far from shore -> position is probably fake
    isT = (p.receiver.values == 'T'); ds = p.dist_shore_km.values
    p['tfar85'] = (isT & (ds > 85)).astype(np.float32); p['tfar75'] = (isT & (ds > 75)).astype(np.float32)
    p['rssi_res'] = np.where(isT, p.rssi.values - (-60 - 0.33 * np.minimum(ds, 75)), np.nan)
    p['rssi_res_abs'] = np.abs(p.rssi_res.values)
    # drift vs current
    p['cur_cog_diff'] = cdiff(cog, p.current_dir.values)
    p['sog_minus_cur'] = np.abs(sog - p.current_speed.values)
    p['slow'] = (sog < 1.0).astype(np.float32)
    # rssi split by receiver
    rs = p.rssi.values.copy(); p['rssi_S'] = np.where(p.sat.values == 1, rs, np.nan); p['rssi_T'] = np.where(p.sat.values == 0, rs, np.nan)
    # ---- region geometry
    ports = T['ports'][T['ports'].region == region].reset_index(drop=True)
    dp = np.stack([hav(lat, lon, r.lat, r.lon) for r in ports.itertuples()], 1)
    p['d_port'] = dp.min(1)
    kind = ports.kind.values
    p['d_port_comm'] = dp[:, kind == 'commercial'].min(1); p['d_port_fish'] = dp[:, kind == 'fishing'].min(1)
    p['d_anch'] = dp[:, kind == 'offshore_anchorage'].min(1)
    p['near_port15'] = (p.d_port < 15).astype(np.float32); p['near_anch20'] = (p.d_anch < 20).astype(np.float32)
    # destination
    dcoord = ports.set_index('port_id')[['lat', 'lon']]
    dest = p.destination.fillna('')
    dl = dest.map(dcoord.lat).values; dn = dest.map(dcoord.lon).values
    p['d_dest'] = hav(lat, lon, dl, dn)
    p['brg_dest_diff'] = cdiff(bearing(lat, lon, dl, dn), cog)
    p['toward_dest'] = (p.brg_dest_diff < 45).astype(np.float32)
    p['dest_na'] = np.isnan(dl).astype(np.float32)
    # protected zones
    z = T['zones'][T['zones'].region == region]
    inz = np.zeros(n, bool); dzone = np.full(n, 9999.0)
    for zid, zz in z.groupby('zone_id'):
        zz = zz.sort_values('vertex'); poly = zz[['lon', 'lat']].values
        inz |= Path(poly).contains_points(np.c_[lon, lat])
        dzone = np.minimum(dzone, np.min([hav(lat, lon, a, b) for a, b in zip(zz.lat.values, zz.lon.values)], axis=0))
    p['in_zone'] = inz.astype(np.float32); p['d_zone'] = dzone
    p['near_zone10'] = (dzone < 10).astype(np.float32)
    p['in_zone_active'] = (inz & (sog > 1)).astype(np.float32)
    # sector + licence validity
    sec = T['sectors'][T['sectors'].region == region]
    li = np.floor((lat - sec.lat_min.min()) / 2).astype(int); lj = np.floor((lon - sec.lon_min.min()) / 2).astype(int)
    nlon = int(round((sec.lon_max.max() - sec.lon_min.min()) / 2))
    pre = region
    p['sec_i'] = li; p['sec_j'] = lj
    p['day'] = (ts // 86400).astype(np.int64); p['pid'] = np.arange(n)
    p['sector_id'] = pre + pd.Series(li).astype(str) + '-' + pd.Series(lj).astype(str)

    # ---------- aggregate ----------
    g = p.groupby('c')
    out = pd.DataFrame(index=np.arange(len(ships)))
    mean_cols = ['sog', 'dist_shore_km', 'depth_m', 'wind_speed', 'wave_height', 'current_speed', 'is_night', 'draught',
                 'ns0', 'ns1', 'ns2', 'ns5', 'ns7', 'ns8', 'ns15', 'sat', 'clsB', 'mt3', 'sb_a', 'sb_b', 'sb_c', 'sb_d', 'sb_e', 'sb_f', 'sb_g',
                 'st_anchor_mis', 'st_fish_slow', 'st_uw_still', 'still_nostatus', 'jump40', 'jump100', 'gap1h', 'gap2h', 'gap4h',
                 'slow', 'near_port15', 'near_anch20', 'toward_dest', 'dest_na', 'in_zone', 'near_zone10', 'in_zone_active',
                 'dcog', 'turn_rate', 'hdg_diff', 'rot_abs', 'dsog', 'cur_cog_diff', 'sog_minus_cur', 'rssi', 'rssi_S', 'rssi_T',
                 'd_port', 'd_port_comm', 'd_port_fish', 'd_anch', 'd_dest', 'brg_dest_diff', 'tfar85', 'tfar75', 'rssi_res', 'rssi_res_abs']
    A = g[mean_cols].mean().add_prefix('m_')
    S = g[['sog', 'dist_shore_km', 'depth_m', 'dcog', 'turn_rate', 'hdg_diff', 'rssi', 'draught', 'dsog', 'imp_ratio']].std().add_prefix('sd_')
    MX = g[['sog', 'dist_shore_km', 'depth_m', 'imp', 'dt', 'dcog', 'turn_rate', 'd_port', 'd_dest', 'draught', 'rssi']].max().add_prefix('mx_')
    MN = g[['sog', 'dist_shore_km', 'depth_m', 'd_port', 'd_anch', 'd_zone', 'd_dest', 'draught', 'rssi']].min().add_prefix('mn_')
    Q = g[['sog', 'dcog', 'imp_ratio', 'dt', 'turn_rate']].quantile([.1, .5, .9]).unstack().pipe(lambda d: d.set_axis([f'q{int(b*100)}_{a}' for a, b in d.columns], axis=1))
    out = pd.concat([A, S, MX, MN, Q], axis=1)
    out['tfar85_n'] = g.tfar85.sum(); out['tfar75_n'] = g.tfar75.sum(); out['rssi_res_max'] = g.rssi_res_abs.max(); out['rssi_res_sd'] = g.rssi_res.std()
    out['jump_n40'] = g.jump40.sum(); out['jump_n100'] = g.jump100.sum()
    out['gap_n2h'] = g.gap2h.sum(); out['gap_n4h'] = g.gap4h.sum()
    out['t0'] = g.ts.min(); out['t1'] = g.ts.max(); out['hours'] = (out.t1 - out.t0) / 3600
    # time spent in gaps > 1h as share of track
    p['gap_excess'] = np.where(dt > 3600, dt, 0.0)
    out['gap_time_share'] = g.gap_excess.sum() / np.maximum(out.t1 - out.t0, 1)
    # geometry
    out['lat_med'] = g.lat.median(); out['lon_med'] = g.lon.median()
    out['path_km'] = g.dist.sum()
    lat0 = g.lat.first(); lon0 = g.lon.first(); lat1 = g.lat.last(); lon1 = g.lon.last()
    out['net_km'] = hav(lat0.values, lon0.values, lat1.values, lon1.values)
    out['straight'] = out.net_km / np.maximum(out.path_km, 0.1)
    kmy = 111.2; kmx = 111.2 * np.cos(np.radians(out.lat_med.values))
    out['bbox_y'] = (g.lat.max() - g.lat.min()) * kmy; out['bbox_x'] = (g.lon.max() - g.lon.min()) * kmx
    out['bbox_area'] = np.log1p(out.bbox_x * out.bbox_y); out['bbox_diag'] = np.sqrt(out.bbox_x ** 2 + out.bbox_y ** 2)
    out['path_per_hour'] = out.path_km / np.maximum(out.hours, 1)
    out['rg'] = np.sqrt((((p.lat - p.c.map(out.lat_med)) * kmy) ** 2 + ((p.lon - p.c.map(out.lon_med)) * kmx.mean()) ** 2).groupby(p.c).mean())
    # cumulative turning in sliding windows (purse seine circles)
    sd = np.nan_to_num(p.sdcog.values)
    cs = np.cumsum(sd)
    W = 12
    wsum = cs[W:] - cs[:-W]; same_w = codes[W:] == codes[:-W]
    p['wturn'] = np.r_[np.full(W, np.nan), np.where(same_w, np.abs(wsum), np.nan)]
    out['wturn_max'] = p.groupby('c').wturn.max(); out['wturn_q90'] = p.groupby('c').wturn.quantile(.9)
    out['circ_share'] = (p.wturn > 270).groupby(p.c).mean()
    # sog regime changes
    sb = (sog >= 1.5).astype(int) + (sog >= 5).astype(int) + (sog >= 8).astype(int)
    chg = np.r_[0, (sb[1:] != sb[:-1]) & (codes[1:] == codes[:-1])]
    out['regime_changes'] = pd.Series(chg).groupby(codes).sum().values / np.maximum(out.hours.values, 1)
    # largest gap: displacement and implied speed; position in track
    idx = p.groupby('c').dt.idxmax().dropna().astype(int)
    gi = idx.values
    gapdt = dt[gi]; gdist = dist[gi]
    out.loc[idx.index, 'biggap_h'] = gapdt / 3600
    out.loc[idx.index, 'biggap_km'] = gdist
    out.loc[idx.index, 'biggap_imp'] = gdist / np.maximum(gapdt, 1) * 3600 / 1.852
    t0 = out.t0.reindex(idx.index).values; t1 = out.t1.reindex(idx.index).values
    out.loc[idx.index, 'biggap_pos'] = (ts[gi] - t0) / np.maximum(t1 - t0, 1)
    out.loc[idx.index, 'biggap_shore'] = p.dist_shore_km.values[gi]
    out.loc[idx.index, 'biggap_sog_before'] = sog[np.maximum(gi - 1, 0)]
    out.loc[idx.index, 'biggap_sog_after'] = sog[gi]
    out.loc[idx.index, 'biggap_sat_before'] = p.sat.values[np.maximum(gi - 1, 0)]
    out['biggap_over_med'] = out.biggap_h * 60 / np.maximum(out.q50_dt, 1)
    # dest progress
    d0 = g.d_dest.first(); d1 = g.d_dest.last()
    out['dest_start_km'] = d0; out['dest_end_km'] = d1; out['dest_progress'] = (d0 - d1) / np.maximum(out.path_km, 1)
    out['dest_progress_abs'] = d0 - d1
    out['shore_start'] = g.dist_shore_km.first(); out['shore_end'] = g.dist_shore_km.last()
    # static info changes / consistency
    for c in ['dim_bow', 'dim_stern', 'draught']:
        out[f'nu_{c}'] = g[c].nunique()
    out['nu_dest'] = g.destination.nunique(); out['nu_fw'] = g.firmware.nunique(); out['nu_class'] = g.ais_class.nunique()
    out['nu_hdg_na'] = (p.heading == 511).groupby(p.c).mean()
    out['rot_na'] = (p.rot <= -128).groupby(p.c).mean()
    v = T['vessels'].reindex(ships)
    out['dims_sum_med'] = (p.dim_bow + p.dim_stern).groupby(p.c).median()
    out['dims_sum_first'] = (p.dim_bow + p.dim_stern).groupby(p.c).first(); out['dims_sum_last'] = (p.dim_bow + p.dim_stern).groupby(p.c).last()
    out['len_reg'] = v.length_m.values
    out['len_mis_med'] = np.abs(out.dims_sum_med - v.length_m.values)
    out['len_mis_first'] = np.abs(out.dims_sum_first - v.length_m.values); out['len_mis_last'] = np.abs(out.dims_sum_last - v.length_m.values)
    lm = np.abs((p.dim_bow + p.dim_stern).values - v.length_m.reindex(sid).values) > 8
    out['len_mis_share'] = pd.Series(lm.astype(float)).groupby(codes).mean().values
    out['draught_rel'] = out.m_draught / np.maximum(v.length_m.values, 1)
    out['draught_range'] = out.mx_draught - out.mn_draught
    # firmware as ordinal (version number), changes only
    # ---- vessel table
    out['vtype'] = pd.Categorical(v.vessel_type.values, categories=['fishing', 'cargo', 'tanker', 'research', 'reefer', 'bunker', 'tug']).codes
    out['gt'] = np.log1p(v.gross_tonnage.values); out['year_built'] = v.year_built.values; out['has_imo'] = v.has_imo.values
    out['owner_fleet'] = v.owner_id.map(T['vessels'].owner_id.value_counts()).values
    out['len'] = v.length_m.values
    # ---- registry history
    rh = T['rh'].copy(); rh['d'] = epoch_s(rh.date) // 86400
    rh = rh[rh.ship_id.isin(ships)]
    t0d = (out.t0.values // 86400)
    t0map = pd.Series(t0d, index=ships)
    rh['dd'] = rh.ship_id.map(t0map) - rh.d
    rg = rh.groupby('ship_id')
    out['rh_n'] = pd.Series(rg.size()).reindex(ships).fillna(0).values
    out['rh_flag'] = rh[rh.field == 'flag'].groupby('ship_id').size().reindex(ships).fillna(0).values
    out['rh_name'] = rh[rh.field == 'name'].groupby('ship_id').size().reindex(ships).fillna(0).values
    out['rh_last_days'] = rg.dd.min().reindex(ships).values
    out['rh_first_days'] = rg.dd.max().reindex(ships).values
    out['rh_recent365'] = rh[rh.dd <= 365].groupby('ship_id').size().reindex(ships).fillna(0).values
    out['rh_recent180'] = rh[rh.dd <= 180].groupby('ship_id').size().reindex(ships).fillna(0).values
    # ---- port calls
    pc = T['pc'][T['pc'].ship_id.isin(ships)].copy()
    pc['a'] = epoch_s(pc.arrival); pc['dpt'] = epoch_s(pc.departure)
    pc['stay_h'] = (pc.dpt - pc.a) / 3600
    pc = pc.merge(T['ports'][['port_id', 'kind']], on='port_id', how='left')
    pc['t0'] = pc.ship_id.map(pd.Series(out.t0.values, index=ships))
    pc['since'] = (pc.t0 - pc.dpt) / 86400
    pcg = pc.groupby('ship_id')
    out['pc_n'] = pcg.size().reindex(ships).fillna(0).values
    out['pc_stay_mean'] = pcg.stay_h.mean().reindex(ships).values; out['pc_stay_sum'] = pcg.stay_h.sum().reindex(ships).fillna(0).values
    out['pc_since_last'] = pc[pc.since > -30].groupby('ship_id').since.min().reindex(ships).values
    out['pc_fishport'] = (pc.kind == 'fishing').groupby(pc.ship_id).mean().reindex(ships).values
    out['pc_nports'] = pcg.port_id.nunique().reindex(ships).fillna(0).values
    # ---- licences
    lic = T['lic'][T['lic'].ship_id.isin(ships)].copy()
    lic['vf'] = epoch_s(lic.valid_from) // 86400; lic['vt'] = epoch_s(lic.valid_to) // 86400
    lg = lic.groupby('ship_id')
    out['lic_n'] = lg.size().reindex(ships).fillna(0).values
    for gname in ['trawl', 'longline', 'purse_seine']:
        out[f'lic_{gname}'] = lic[lic.gear == gname].groupby('ship_id').size().reindex(ships).fillna(0).values
    day0 = pd.Series(out.t0.values // 86400, index=ships); day1 = pd.Series(out.t1.values // 86400, index=ships)
    lic['d0'] = lic.ship_id.map(day0); lic['d1'] = lic.ship_id.map(day1)
    lic['valid_track'] = ((lic.vf <= lic.d0) & (lic.vt >= lic.d1)).astype(float)
    lic['valid_part'] = ((lic.vf <= lic.d1) & (lic.vt >= lic.d0)).astype(float)
    out['lic_valid_any'] = lic.groupby('ship_id').valid_track.max().reindex(ships).fillna(0).values
    out['lic_valid_part'] = lic.groupby('ship_id').valid_part.max().reindex(ships).fillna(0).values
    out['lic_days_left'] = (lic.groupby('ship_id').vt.max().reindex(ships) - day1).values
    out['lic_days_since_start'] = (day0 - lic.groupby('ship_id').vf.min().reindex(ships)).values
    # ping-level licence match
    m = p[['c', 'pid', 'ship_id', 'sector_id', 'day', 'sog']].merge(lic[['ship_id', 'sector_id', 'gear', 'vf', 'vt']], on=['ship_id', 'sector_id'], how='inner')
    m['ok'] = ((m.day >= m.vf) & (m.day <= m.vt))
    base_sec = m.groupby(['c', 'pid']).agg(ok=('ok', 'max')).reset_index()
    out['lic_sector_share'] = base_sec.groupby('c').size().reindex(out.index).fillna(0).values / p.groupby('c').size().values
    out['lic_ok_share'] = base_sec[base_sec.ok].groupby('c').size().reindex(out.index).fillna(0).values / p.groupby('c').size().values
    for gname in ['trawl', 'longline', 'purse_seine']:
        mm = m[(m.gear == gname) & m.ok]
        out[f'lic_ok_{gname}'] = mm.drop_duplicates(['c', 'pid']).groupby('c').size().reindex(out.index).fillna(0).values / p.groupby('c').size().values
    fishlike = (p.sog.values > 1.5) & (p.sog.values < 9.5)
    nf = pd.Series(fishlike.astype(float)).groupby(codes).sum().values
    okp = base_sec[base_sec.ok]
    okp = okp[fishlike[okp.pid.values]]
    out['lic_ok_fishshare'] = okp.groupby('c').size().reindex(out.index).fillna(0).values / np.maximum(nf, 1)
    secany = base_sec[fishlike[base_sec.pid.values]]
    out['lic_sec_fishshare'] = secany.groupby('c').size().reindex(out.index).fillna(0).values / np.maximum(nf, 1)
    out['zone_fishshare'] = pd.Series(p.in_zone.values * fishlike).groupby(codes).sum().values / np.maximum(nf, 1)
    out['fish_share'] = nf / p.groupby('c').size().values
    out.index = ships; out.index.name = 'ship_id'
    log('per-ship features:', out.shape)
    return out

def pair_features(p, out, T, region, label=None, radius_km=3.0, bucket_s=1800):
    """p: pings frame with c, ship_id, ts, lat, lon, sog. Finds ships that stay close together."""
    ships = out.index.values
    q = p[['c', 'ts', 'lat', 'lon', 'sog']].copy()
    q['b'] = (q.ts // bucket_s).astype(np.int64)
    q = q.groupby(['c', 'b']).agg(lat=('lat', 'mean'), lon=('lon', 'mean'), sog=('sog', 'mean')).reset_index()
    q = q.sort_values('b'); bs = q.b.values
    ub, start = np.unique(bs, return_index=True); end = np.r_[start[1:], len(q)]
    cl = np.cos(np.radians(q.lat.mean()))
    X = np.c_[q.lat.values * 111.2, q.lon.values * 111.2 * cl]
    cc = q.c.values; sg = q.sog.values
    pa, pb, pbk, dd = [], [], [], []
    for s, e, b in zip(start, end, ub):
        if e - s < 2: continue
        tree = cKDTree(X[s:e]); pr = tree.query_pairs(radius_km, output_type='ndarray')
        if len(pr) == 0: continue
        i, j = pr[:, 0] + s, pr[:, 1] + s
        k = cc[i] != cc[j]; i, j = i[k], j[k]
        pa.append(cc[i]); pb.append(cc[j]); pbk.append(np.full(len(i), b)); dd.append(np.hypot(*(X[i] - X[j]).T))
    if not pa: return pd.DataFrame(index=ships)
    pa = np.concatenate(pa); pb = np.concatenate(pb); pbk = np.concatenate(pbk); dd = np.concatenate(dd)
    # both directions
    A = pd.DataFrame({'a': np.r_[pa, pb], 'b': np.r_[pb, pa], 'bk': np.r_[pbk, pbk], 'd': np.r_[dd, dd]})
    # speed of each ship in the bucket
    sgmap = pd.Series(sg, index=pd.MultiIndex.from_arrays([cc, q.b.values]))
    A['sa'] = sgmap.reindex(pd.MultiIndex.from_arrays([A.a, A.bk])).values
    A['sb'] = sgmap.reindex(pd.MultiIndex.from_arrays([A.b, A.bk])).values
    A['both_slow'] = ((A.sa < 4) & (A.sb < 4)).astype(float)
    pair = A.groupby(['a', 'b']).agg(nb=('bk', 'nunique'), dmin=('d', 'min'), dmean=('d', 'mean'), slow=('both_slow', 'mean'), sa=('sa', 'mean'), sb=('sb', 'mean')).reset_index()
    vt = pd.Series(out.vtype.values, index=np.arange(len(out)))
    pair['vt_b'] = pair.b.map(vt); pair['len_b'] = pair.b.map(pd.Series(out.len.values, index=np.arange(len(out))))
    pair['fish_b'] = pair.b.map(pd.Series(out.m_ns7.values, index=np.arange(len(out))))
    pair['sat_b'] = pair.b.map(pd.Series(out.m_sat.values, index=np.arange(len(out))))
    # best partner per ship = most contact buckets
    pair = pair.sort_values(['a', 'nb'], ascending=[True, False])
    best = pair.drop_duplicates('a').set_index('a')
    F = pd.DataFrame(index=np.arange(len(out)))
    F['pr_n_partners'] = pair.groupby('a').size().reindex(F.index).fillna(0)
    F['pr_n_partners3'] = pair[pair.nb >= 3].groupby('a').size().reindex(F.index).fillna(0)
    F['pr_best_nb'] = best.nb.reindex(F.index).fillna(0)
    F['pr_best_dmin'] = best.dmin.reindex(F.index); F['pr_best_dmean'] = best.dmean.reindex(F.index)
    F['pr_best_slow'] = best.slow.reindex(F.index); F['pr_best_sb'] = best.sb.reindex(F.index)
    F['pr_best_vt'] = best.vt_b.reindex(F.index).fillna(-1); F['pr_best_len'] = best.len_b.reindex(F.index)
    F['pr_best_fish'] = best.fish_b.reindex(F.index)
    F['pr_best_sat'] = best.sat_b.reindex(F.index)
    F['pr_best_mutual'] = 0.0
    bp = best.b.reindex(F.index)
    # mutual best partner
    bmap = best.b
    mut = [(bmap.get(int(x), -1) == i) if x == x else False for i, x in zip(F.index, bp.values)]
    F['pr_best_mutual'] = np.array(mut, float)
    # weighted number of slow pair-buckets
    F['pr_slow_buckets'] = (pair.nb * pair.slow).groupby(pair.a).sum().reindex(F.index).fillna(0)
    F['pr_sum_nb'] = pair.groupby('a').nb.sum().reindex(F.index).fillna(0)
    F.index = ships
    return F
