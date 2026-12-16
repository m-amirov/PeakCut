"""Subject-aware camera policy for Story shots. No model or identity claims."""
from __future__ import annotations

import math
from statistics import median

VERSION = "subject-framing-v2"
FACE_ROLES = {"speaking_subject", "listener_reaction"}
SWITCH_MIN_MARGIN = 0.35
SWITCH_MIN_SAMPLES = 2
SWITCH_MAX_UNCONFIRMED_GAP = 0.35


def box(value):
    try:
        x, y, w, h = (float(value[k]) for k in ("x", "y", "w", "h"))
    except (TypeError, KeyError, ValueError):
        return None
    if not all(map(math.isfinite, (x, y, w, h))) or min(x, y) < 0 or min(w, h) <= 0 or x >= 1 or y >= 1 or x+w > 1.001 or y+h > 1.001:
        return None
    return dict(x=x, y=y, w=min(w, 1-x), h=min(h, 1-y))


def center(b):
    return b['x']+b['w']/2, b['y']+b['h']/2


def iou(a, b):
    x = max(0., min(a['x']+a['w'], b['x']+b['w'])-max(a['x'], b['x']))
    y = max(0., min(a['y']+a['h'], b['y']+b['h'])-max(a['y'], b['y']))
    return x*y/max(1e-12, a['w']*a['h']+b['w']*b['h']-x*y)


def points(rows):
    out = {}
    for r in rows or []:
        try:
            t = float(r['time']); b = box(r['box']); c = float(r.get('confidence') or 0.)
            if b and math.isfinite(t) and math.isfinite(c):
                out[t] = {'time': t, 'box': b, 'confidence': max(0., min(1., c)),
                          **{k: r[k] for k in ('track_id', 'speaker_confirmed', 'cut_before') if k in r}}
        except (TypeError, KeyError, ValueError):
            continue
    return [out[t] for t in sorted(out)]


def choose_track(tracks, *, role, confirmed, reference_box, anchor_points, sample_times, start, end):
    """Use time-local ASD evidence first; a static scene box is a seed, not a filter.

    Never turn an arbitrary visual track into confirmed speaker identity. A
    failed/ambiguous association is reported, not silently switched to a face.
    """
    times = sorted(set(float(t) for t in sample_times))
    ref = box(reference_box)
    anchors = [p for p in points(anchor_points) if start <= p['time'] <= end]
    result = {'version': VERSION, 'role': role, 'confirmed_speaker_evidence': bool(confirmed),
              'status': 'UNRESOLVED', 'sample_count': len(times), 'candidate_tracks': [],
              'selected_track_id': None, 'observed_points': []}
    if role not in FACE_ROLES or not times or end <= start:
        return {**result, 'reason': 'no_face_intent_or_samples'}
    interval = median([b-a for a,b in zip(times,times[1:])]) if len(times)>1 else end-start
    tolerance = max(.13, min(.45, interval*1.6))
    ranked = []
    for tr in tracks or []:
        ps = [p for p in points(tr.get('observations')) if start <= p['time'] <= end]
        if not ps:
            continue
        coverage = sum(any(abs(p['time']-t)<=.0011 for p in ps) for t in times)/len(times)
        gaps = [ps[0]['time']-start, end-ps[-1]['time'], *[b['time']-a['time'] for a,b in zip(ps,ps[1:])]]
        max_gap = max(gaps)
        matches = []
        for p in ps:
            if anchors:
                nearest = min(anchors,key=lambda a:abs(a['time']-p['time']))
                if abs(nearest['time']-p['time'])<=tolerance:
                    matches.append(iou(p['box'],nearest['box']))
        if anchors:
            good = sum(x>=.20 for x in matches)
            association = sum(matches)/len(matches) if matches else 0.
            matched = good >= min(2,len(anchors)) and good/max(1,len(matches)) >= .55
        elif ref:
            # The static reference only seeds a track. It must not reject
            # its later motion merely because the subject left that box.
            association = max(iou(p['box'], ref) for p in ps)
            matched = association >= .20
        else:
            association, matched = 0., not confirmed
        conf = sum(p['confidence'] for p in ps)/len(ps)
        area = median([p['box']['w']*p['box']['h'] for p in ps])
        score = 2*association + coverage + .2*conf + .2*min(1., area/.08)
        row = {'track_id': tr.get('id'), 'coverage': round(coverage,4), 'max_gap_s': round(max_gap,4),
               'association': round(association,4), 'association_matched': matched, 'score': round(score,4)}
        result['candidate_tracks'].append(row)
        ranked.append((score, row, ps, matched, coverage, max_gap))
    ranked.sort(key=lambda x:(-x[0],str(x[1]['track_id'])))
    eligible = [r for r in ranked if r[3]]
    if not eligible:
        return {**result, 'reason': 'no_reference_bound_track' if ref or anchors or confirmed else 'no_visual_track'}
    score,row,ps,_,coverage,gap = eligible[0]
    # Ambiguous reference matches cannot establish identity or reaction intent.
    if len(eligible)>1 and (confirmed or ref or anchors) and score-eligible[1][0]<.12:
        return {**result, 'reason':'ambiguous_reference_match'}
    result.update(selected_track_id=row['track_id'], observed_points=ps,
                  selection_reason='time_local_anchor' if anchors else 'scene_reference_seed' if ref else 'dominant_visual_track',
                  coverage=round(coverage,4), max_gap_s=round(gap,4),
                  identity_credit='existing_evidence_only' if confirmed else 'NOT_CONFIRMED')
    if coverage < .70 or gap > max(.45, min(.75, interval*3)):
        return {**result, 'reason':'insufficient_temporal_coverage'}
    return {**result, 'status':'TRACK_SELECTED', 'reason':'source_track_selected'}


def _speaker_windows(evidence, start, end):
    """Return only explicitly confirmed, source-timestamped speaker windows."""
    if not isinstance(evidence, dict):
        return []
    nested = evidence.get('active_speaker_evidence')
    sources = [evidence]
    if isinstance(nested, dict):
        sources.insert(0, nested)
    rows = []
    seen = set()
    for source in sources:
        values = []
        for key in ('windows', 'speaker_windows', 'active_speaker_windows', 'switches'):
            value = source.get(key)
            if isinstance(value, list):
                values.extend(value)
        for row in values:
            if not isinstance(row, dict):
                continue
            status = str(row.get('status') or source.get('status') or '').upper()
            if status not in {'CONFIRMED', 'ELIGIBLE', 'PASS', 'ACCEPTED'}:
                continue
            try:
                left = float(row.get('source_start', row.get('start')))
                right = float(row.get('source_end', row.get('end')))
            except (TypeError, ValueError):
                continue
            track_id = row.get('face_track_id') or row.get('track_id') or row.get('subject_track_id')
            if not track_id or right <= start or left >= end:
                continue
            key = (round(left, 6), round(right, 6), str(track_id))
            if key in seen:
                continue
            seen.add(key)
            try:
                score = float(row.get('score_logit', row.get('score', row.get('confidence', 0.0))) or 0.0)
            except (TypeError, ValueError):
                score = 0.0
            trajectory = row.get('trajectory') or row.get('points')
            crop = row.get('crop_trajectory')
            if not trajectory and isinstance(crop, dict):
                trajectory = crop.get('points')
            rows.append({'source_start': max(start, left), 'source_end': min(end, right),
                         'track_id': str(track_id), 'score': score,
                         'points': trajectory if isinstance(trajectory, list) else [],
                         'status': status})
    return sorted(rows, key=lambda row: (row['source_start'], row['source_end'], row['track_id']))


def _track_evidence_support(track, window, *, allow_track_id=False):
    """Bind an ASD window to a local track using source-space evidence.

    A local tracker ID is only an index within one detector run.  It may be
    reused after a cut or after reacquisition, so it is never identity proof
    by default.  The opt-in ID path remains available only for legacy callers
    that have an independently verified, same-run namespace.
    """
    if allow_track_id and not points(window.get('points')) and str(track.get('id')) == str(window.get('track_id')):
        return 1.0, 'track_id_legacy'
    evidence = points(window.get('points'))
    observations = points(track.get('observations'))
    if not evidence or not observations:
        return 0.0, 'no_spatial_evidence'
    overlaps = []
    for point in evidence:
        if not window['source_start'] - 0.001 <= point['time'] <= window['source_end'] + 0.001:
            continue
        nearest = min(observations, key=lambda row: abs(row['time'] - point['time']))
        if abs(nearest['time'] - point['time']) <= 0.18:
            overlaps.append(iou(nearest['box'], point['box']))
    if not overlaps or sum(value >= .20 for value in overlaps) < 2:
        return 0.0, 'insufficient_spatial_evidence'
    return sum(overlaps) / len(overlaps), 'source_box_overlap'


def choose_track_sequence(tracks, *, role, confirmed, reference_box, anchor_points, sample_times,
                          start, end, speaker_evidence=None, allow_track_id=False):
    """Select a track path with confirmed ASD switching and hysteresis.

    A switch is admitted only when the evidence binds to a local face track and
    remains present for two samples. Missing/ambiguous windows retain the last
    track briefly, then fall back to the primary visual decision. This is
    continuity evidence, not identity recognition.
    """
    windows = _speaker_windows(speaker_evidence, start, end) if role == 'speaking_subject' else []
    track_rows = {str(track.get('id')): track for track in tracks or []}
    bound = []
    for window in windows:
        candidates = []
        for track in tracks or []:
            support, method = _track_evidence_support(track, window, allow_track_id=allow_track_id)
            if support >= .20:
                candidates.append((support, str(track.get('id')), method))
        candidates.sort(key=lambda row: (-row[0], row[1]))
        if (candidates and (candidates[0][0] >= .45 or candidates[0][2] == 'track_id_legacy') and
                (len(candidates) == 1 or candidates[0][2] == 'track_id_legacy' or
                 candidates[0][0] - candidates[1][0] >= .12)):
            bound.append({**window, 'local_track_id': candidates[0][1],
                          'support': round(candidates[0][0], 4),
                          'binding': candidates[0][2]})
    result = choose_track(tracks, role=role, confirmed=confirmed, reference_box=reference_box,
                          anchor_points=anchor_points, sample_times=sample_times,
                          start=start, end=end)
    if result.get('status') != 'TRACK_SELECTED':
        # A stale saved anchor must not make us choose an arbitrary larger
        # face.  A confirmed speaker can be reacquired only when the current
        # source interval has its own spatial ASD evidence.
        if role != 'speaking_subject' or not confirmed or not bound:
            return {**result, 'speaker_windows': bound,
                    'switch_status': 'NO_SPATIAL_EVIDENCE' if windows else 'NOT_REQUESTED'}
        aggregate = {}
        for row in bound:
            item = aggregate.setdefault(row['local_track_id'], {'support': 0.0, 'windows': 0})
            item['support'] += float(row.get('support') or 0.0)
            item['windows'] += 1
        primary_id = max(aggregate, key=lambda track_id: (
            aggregate[track_id]['support'], aggregate[track_id]['windows'], track_id))
        primary_track = track_rows.get(primary_id)
        primary_points = points(primary_track.get('observations')) if primary_track else []
        primary_points = [point for point in primary_points if start <= point['time'] <= end]
        times = sorted(set(float(value) for value in sample_times if start <= float(value) <= end))
        coverage = (sum(any(abs(point['time'] - value) <= .18 for point in primary_points)
                        for value in times) / len(times)) if times else 0.0
        if not primary_points or coverage < .70:
            return {**result, 'speaker_windows': bound,
                    'switch_status': 'SPATIAL_REACQUISITION_INSUFFICIENT'}
        result.update(status='TRACK_SELECTED', selected_track_id=primary_id,
                      observed_points=primary_points, coverage=round(coverage, 4),
                      selection_reason='spatial_asd_reacquisition',
                      identity_credit='existing_evidence_only')
    primary = str(result.get('selected_track_id'))
    sequence = []
    switches = []
    current = primary
    pending = None
    pending_count = 0
    last_confirmed = start
    times = sorted(set(float(value) for value in sample_times if start <= float(value) <= end))
    for timestamp in times:
        active = [row for row in bound if row['source_start'] - .001 <= timestamp <= row['source_end'] + .001]
        ranked = sorted(active, key=lambda row: (-row['score'], -row['support'], row['local_track_id']))
        winner = ranked[0] if ranked else None
        if winner:
            last_confirmed = timestamp
            candidate = winner['local_track_id']
            current_score = max((row['score'] for row in active if row['local_track_id'] == current), default=0.0)
            exclusive = len({row['local_track_id'] for row in active}) == 1
            if candidate != current and (exclusive or winner['score'] - current_score >= SWITCH_MIN_MARGIN):
                if pending == candidate:
                    pending_count += 1
                else:
                    pending, pending_count = candidate, 1
                if pending_count >= SWITCH_MIN_SAMPLES:
                    switches.append({'time': round(timestamp, 3), 'from_track_id': current,
                                     'to_track_id': candidate, 'reason': 'confirmed_asd_hysteresis',
                                     'score_margin': round(winner['score'] - current_score, 4)})
                    current, pending, pending_count = candidate, None, 0
            else:
                pending, pending_count = None, 0
        elif timestamp - last_confirmed > SWITCH_MAX_UNCONFIRMED_GAP:
            pending, pending_count = None, 0
            current = primary
        sequence.append({'time': timestamp, 'track_id': current,
                         'speaker_confirmed': bool(winner and winner['local_track_id'] == current)})
    selected = []
    for row in sequence:
        track = track_rows.get(row['track_id'])
        if not track:
            continue
        observations = points(track.get('observations'))
        if not observations:
            continue
        nearest = min(observations, key=lambda point: abs(point['time'] - row['time']))
        if abs(nearest['time'] - row['time']) <= .18:
            selected.append({**nearest, 'track_id': row['track_id'],
                             'speaker_confirmed': row['speaker_confirmed']})
    if not selected:
        selected = list(result.get('observed_points') or [])
    for left, right in zip(selected, selected[1:]):
        if left.get('track_id') != right.get('track_id') and right.get('speaker_confirmed'):
            right['cut_before'] = True
    result.update({'observed_points': selected, 'speaker_windows': bound,
                   'track_sequence': sequence, 'switches': switches,
                   'switch_count': len(switches),
                   'switch_status': 'CONFIRMED' if switches else 'NOT_REQUESTED' if not windows else 'NO_SWITCH_PROVEN'})
    return result


def visible_span(width, height):
    if width<=0 or height<=0:
        raise ValueError('invalid source dimensions')
    return min(1., 9/16*height/width), min(1., 16/9*width/height)


def axis_interval(pos, size, span):
    # Mirrors cinematic_contract._crop_axis_margin; no zoom after proof.
    room=max(0.,(span-size)/2-.002)
    margin=max(0., min(max(.012,size*.22),room,pos,max(0.,1-pos-size)))
    low=max(span/2,pos+size+margin-span/2)
    high=min(1-span/2,pos-margin+span/2)
    return (low,high) if low<=high+1e-9 else None


def camera_path(observations, width, height):
    """Hold a stable center when possible; move only as containment requires.

    Use a short lookahead to avoid late pans. If geometry makes a face too
    wide, return unresolved, not a fictitious full-face containment proof.
    """
    ps=points(observations)
    vw,vh=visible_span(width,height)
    bounds=[]
    for p in ps:
        b=p['box']; x=axis_interval(b['x'],b['w'],vw); y=axis_interval(b['y'],b['h'],vh)
        if x is None or y is None:
            return [], 'face_cannot_fit_full_frame'
        bounds.append((x,y))
    if not ps:
        return [], 'no_observations'
    out=[]; prev=None
    for i,p in enumerate(ps):
        nearby = [i]
        for j in range(i+1, min(i+4, len(ps))):
            if ps[j].get('cut_before') or ps[j]['time']-p['time'] > .5:
                break
            nearby.append(j)
        desired=center(p['box']) if prev is None or p.get('cut_before') else prev
        current=[]
        for axis in (0,1):
            low,high=bounds[i][axis]
            for j in nearby[1:]:
                a,b=bounds[j][axis]
                if max(low,a)>min(high,b): break
                low,high=max(low,a),min(high,b)
            current.append(max(low,min(high,desired[axis])))
        prev=tuple(current)
        out.append({**p,'center_x':prev[0],'center_y':prev[1]})
    return out, 'containment_constrained_lookahead'


def visual_fallback_path(tracks, width, height, reference_box=None):
    """Recover a locally visible face without claiming speaker identity."""
    ref = box(reference_box)
    ranked = []
    for track in tracks or []:
        ps = points(track.get('observations'))
        if not ps:
            continue
        association = max((iou(p['box'], ref) for p in ps), default=0.) if ref else 0.
        weight = sum(p['confidence'] * math.sqrt(p['box']['w'] * p['box']['h']) for p in ps)
        ranked.append((association >= .20, weight, len(ps), str(track.get('id')), ps))
    for _, _, _, _, ps in sorted(ranked, key=lambda row: row[:4], reverse=True):
        path, reason = camera_path(ps, width, height)
        if path:
            return path, 'visual_face_fallback_identity_unconfirmed'
    if ranked:
        ps = max(ranked, key=lambda row: row[:4])[-1]
        return [{**p, 'center_x': center(p['box'])[0], 'center_y': center(p['box'])[1]}
                for p in ps], 'face_cannot_fit_full_frame'
    return [], 'no_visible_face_track'


def scene_boundary_path(path, start, center_xy, *, cut_before):
    """Render-only anchors at real scene boundaries, never fabricated samples."""
    rows = [dict(p) for p in path or []]
    if not rows:
        return [{'time': float(start), 'center_x': center_xy[0], 'center_y': center_xy[1],
                 'cut_before': bool(cut_before), 'unmeasured_anchor': 'scene_without_face'}]
    first = rows[0]
    if first['time'] > start + .0005:
        return [{'time': float(start), 'center_x': first['center_x'], 'center_y': first['center_y'],
                 'cut_before': bool(cut_before), 'unmeasured_anchor': 'scene_boundary_hold'}, *rows]
    first['cut_before'] = bool(cut_before or first.get('cut_before'))
    return rows


def interpolate(rows, t, fallback):
    if not rows:return fallback
    if t<=rows[0]['time']:return rows[0]['center_x'],rows[0]['center_y']
    if t>=rows[-1]['time']:return rows[-1]['center_x'],rows[-1]['center_y']
    for a,b in zip(rows,rows[1:]):
        if a['time']<=t<=b['time']:
            if b.get('cut_before'):
                return (a['center_x'], a['center_y']) if t < b['time'] else (b['center_x'], b['center_y'])
            f=(t-a['time'])/(b['time']-a['time'])
            return tuple(a[k]+f*(b[k]-a[k]) for k in ('center_x','center_y'))
    return fallback


def audit_applied_path(observations, render_points, fallback, width, height):
    """Compare measured source faces with final crop coordinates, not MP4 pixels."""
    ps=points(observations); vw,vh=visible_span(width,height)
    rows=[]; samples=[]
    try:
        for r in render_points or []:
            t,cx,cy=(float(r[k]) for k in ('time','center_x','center_y'))
            if not all(map(math.isfinite,(t,cx,cy))):raise ValueError('nonfinite applied point')
            rows.append({'time':t,'center_x':cx,'center_y':cy,'cut_before':bool(r.get('cut_before'))})
        rows.sort(key=lambda r:r['time'])
        if any(b['time']<=a['time'] for a,b in zip(rows,rows[1:])):raise ValueError('duplicate applied timestamp')
        fallback=tuple(float(x) for x in fallback)
        if len(fallback)!=2 or not all(map(math.isfinite,fallback)):raise ValueError('invalid static center')
    except (ValueError,TypeError,KeyError):
        return {'status':'NOT_MEASURED','reason':'invalid_applied_path_evidence','sample_count':len(ps)}
    for p in ps:
        cx,cy=interpolate(rows,p['time'],fallback)
        left=max(0.,min(1-vw,cx-vw/2)); top=max(0.,min(1-vh,cy-vh/2)); b=p['box']
        overlap=max(0.,min(left+vw,b['x']+b['w'])-max(left,b['x']))*max(0.,min(top+vh,b['y']+b['h'])-max(top,b['y']))
        fraction=min(1.,overlap/(b['w']*b['h']))
        samples.append({'source_time':p['time'],'visible_fraction':round(fraction,5),'center_x':round(cx,6),'center_y':round(cy,6)})
    velocities=[math.hypot(b['center_x']-a['center_x'],b['center_y']-a['center_y'])/(b['time']-a['time']) for a,b in zip(rows,rows[1:]) if b['time']>a['time'] and not b.get('cut_before')]
    return {'status': 'NOT_MEASURED' if not samples else 'SAMPLED_FACE_CLIPPED' if any(r['visible_fraction']<.999 for r in samples) else 'SAMPLED_FACE_CONTAINED',
            'evidence_scope':'source_box_vs_actual_base_crop_not_decoded_pixels', 'sample_count':len(samples),
            'clipped_samples':sum(r['visible_fraction']<.999 for r in samples),
            'min_visible_fraction':min((r['visible_fraction'] for r in samples),default=None),
            'max_normalized_pan_per_second':round(max(velocities,default=0.),5),'samples':samples}

def composition_safety(observations, render_points, fallback, width, height):
    """Repair a measured clipped base crop only if one safe static crop exists.

    Do not substitute an unrelated face, invent samples, or claim identity.
    Fullscreen Story policy remains intact; infeasible geometry needs review.
    """
    from . import cinematic_contract
    audit = audit_applied_path(observations, render_points, fallback, width, height)
    if audit["status"] == "SAMPLED_FACE_CONTAINED":
        return {"action": "KEEP", "before": audit, "after": audit}
    if audit["status"] != "SAMPLED_FACE_CLIPPED":
        return {"action": "UNRESOLVED", "reason": "missing_or_invalid_observations",
                "before": audit}
    measured = points(observations)
    safe = cinematic_contract.safe_face_center([row["box"] for row in measured], width, height)
    if safe is not None and cinematic_contract.static_crop_safe(
            measured, safe[0], safe[1], width, height):
        after = audit_applied_path(measured, [], safe, width, height)
        if after["status"] == "SAMPLED_FACE_CONTAINED":
            return {"action": "STATIC_CORRECTION", "center": list(safe),
                    "before": audit, "after": after}
    return {"action": "UNRESOLVED", "reason": "no_proven_fullscreen_static_crop",
            "before": audit}
