"""Executable, source-bound video-only editorial commands for native Story rendering.

The retained dialogue timeline is immutable. Commands replace frames, not audio.
The planner does not infer a reaction or causal connection from a face detection.
Semantic approval is supplied as explicit evidence by a human or authorized Director.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

VERSION = 'editorial-direction-v2.1'
FPS = 30
MAX_COMMANDS = 6
KINDS = {'reaction', 'semantic_insert', 'j_cut', 'l_cut'}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _num(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('invalid_numeric_value')
    return float(value)


def _int(value):
    if type(value) is not int:
        raise ValueError('invalid_integer_frame')
    return value


def _box(value):
    if not isinstance(value, dict):
        raise ValueError('missing_source_face_box')
    x, y, w, h = (_num(value.get(k)) for k in ('x', 'y', 'w', 'h'))
    if min(x, y) < 0 or min(w, h) <= 0 or x+w > 1 or y+h > 1:
        raise ValueError('invalid_source_face_box')
    return dict(zip(('x', 'y', 'w', 'h'), (x, y, w, h)))


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def audio_contract(plan):
    """Fingerprint all timeline inputs, not mutable diagnostic metadata."""
    return digest({k: plan.get(k) for k in ('segments', 'retained_dialogue_timeline',
        'source_sha256', 'total_duration', 'semantic_timeline', 'music_segment',
        'music_offset', 'audio_mode')})


def _transition(seg):
    return _num((seg.get('transition') or {}).get('duration') or 0)


def _overlaps(a, b, c, d):
    return min(b, d) - max(a, c) > 0.00001


def _scene_index(scenes, duration):
    result = {}
    for row in scenes:
        sid = str(row.get('id') or '')
        a, b = _num(row.get('start')), _num(row.get('end'))
        if not sid or sid in result or not 0 <= a < b <= duration + 0.001:
            raise ValueError('invalid_or_duplicate_scene')
        result[sid] = {'id': sid, 'start': a, 'end': b}
    return result


def _validate(plan, frame_counts, source_duration, commands, scenes):
    duration = _num(source_duration)
    segments = plan.get('segments') or []
    if plan.get('edit_mode') != 'cinematic_story' or plan.get('active_speaker_vertical_required'):
        raise ValueError('unsupported_edit_mode')
    if len(segments) != len(frame_counts) or not segments or any(type(n) is not int or n <= 0 for n in frame_counts):
        raise ValueError('invalid_native_frame_counts')
    if any(_transition(seg) for seg in segments):
        raise ValueError('crossfade_timeline_not_supported')
    total = (plan.get('semantic_timeline') or {}).get('total_frames')
    expected = _int(total) if total is not None and total != 0 else round(_num(plan['total_duration'])*FPS)
    if sum(frame_counts) != expected:
        raise ValueError('native_frame_clock_mismatch')
    if not 30 - 1/FPS <= _num(plan.get('total_duration')) <= 60 + 1/FPS:
        raise ValueError('duration_out_of_scope')
    if not isinstance(commands, list) or not 0 < len(commands) <= MAX_COMMANDS:
        raise ValueError('invalid_command_count')
    if not isinstance(scenes, list):
        raise ValueError('missing_source_scenes')
    indexed = _scene_index(scenes, duration)
    used_parents, used_ids, used_sources = set(), set(), []
    validated = []
    for row in commands:
        if not isinstance(row, dict):
            raise ValueError('invalid_command')
        cid, kind = row.get('id'), row.get('kind')
        if not isinstance(cid, str) or not cid or cid in used_ids or kind not in KINDS:
            raise ValueError('invalid_command_identity')
        parent = _int(row.get('segment_index'))
        if not 0 <= parent < len(segments) or parent in used_parents:
            raise ValueError('invalid_or_duplicate_parent')
        seg = segments[parent]
        if _num(seg.get('playback_speed', 1)) != 1.0:
            raise ValueError('non_native_speed_parent')
        if _transition(seg) or (parent+1 < len(segments) and _transition(segments[parent+1])):
            raise ValueError('crossfade_parent_not_supported')
        first, count = _int(row.get('start_frame')), _int(row.get('frame_count'))
        n = frame_counts[parent]
        if first < 0 or not 9 <= count <= 90 or first+count > n:
            raise ValueError('invalid_output_frame_window')
        sid = row.get('source_scene_id')
        if not isinstance(sid, str) or sid not in indexed:
            raise ValueError('unknown_source_scene')
        scene = indexed[sid]
        a = _num(row.get('source_start'))
        b = a + count/FPS
        if a < scene['start'] - 0.000001 or b > scene['end'] + 0.000001 or b > duration + 0.000001:
            raise ValueError('insert_outside_scene')
        # Do not reuse footage already present in the base montage. Extensions
        # of adjacent shots are allowed only outside the selected source span.
        if any(_overlaps(a, b, _num(s['source_in']), _num(s['source_out'])) for s in segments):
            raise ValueError('insert_repeats_retained_footage')
        if any(_overlaps(a, b, c, d) for c, d in used_sources):
            raise ValueError('insert_repeats_other_insert')
        if kind == 'j_cut':
            if parent == 0 or first != 0 or sid != str(segments[parent-1].get('source_id')):
                raise ValueError('invalid_j_cut_binding')
            if abs(a - _num(segments[parent-1]['source_out'])) > 1/FPS:
                raise ValueError('j_cut_not_adjacent_to_previous_video')
        if kind == 'l_cut':
            if parent+1 >= len(segments) or first+count != n or sid != str(segments[parent+1].get('source_id')):
                raise ValueError('invalid_l_cut_binding')
            if abs(b - _num(segments[parent+1]['source_in'])) > 1/FPS:
                raise ValueError('l_cut_not_adjacent_to_next_video')
        ev = row.get('evidence')
        if not isinstance(ev, dict) or ev.get('status') != 'APPROVED' or ev.get('origin') not in {'human_source_review', 'authorized_director_source_review', 'local_agent_source_review'}:
            raise ValueError('missing_editorial_approval')
        if ev.get('dialogue_safe') is not True or ev.get('source_sha256') != plan.get('source_sha256'):
            raise ValueError('dialogue_or_source_evidence_missing')
        if not isinstance(ev.get('reason'), str) or not ev['reason'].strip() or not isinstance(ev.get('reference'), str) or not ev['reference'].strip():
            raise ValueError('missing_evidence_reference')
        if ev.get('continuity') not in {'same_event', 'explicit_noncontinuous_montage'}:
            raise ValueError('missing_continuity_evidence')
        role = row.get('visual_subject_role')
        if role not in {'listener_reaction', 'action_or_object'} or kind == 'reaction' and role != 'listener_reaction':
            raise ValueError('unsupported_visual_role')
        if role == 'listener_reaction':
            box = _box(row.get('face_box'))
            center = None
        else:
            box = None
            center = row.get('crop_center')
            if not isinstance(center, list) or len(center) != 2 or not all(0 <= _num(v) <= 1 for v in center):
                raise ValueError('missing_object_composition')
        # Bind evidence to the exact operation, not a generic approval of a clip.
        if ev.get('operation_sha256') != operation_digest(row):
            raise ValueError('stale_operation_evidence')
        normalized = {'id': cid, 'kind': kind, 'segment_index': parent,
                      'start_frame': first, 'frame_count': count, 'source_scene_id': sid,
                      'source_start': a, 'source_end': b, 'scene': scene,
                      'visual_subject_role': role, 'face_box': box, 'crop_center': center,
                      'evidence': copy.deepcopy(ev)}
        for key in ('editorial_purpose', 'retained_dialogue_link', 'source_review',
                    'framing_request'):
            if key in row:
                normalized[key] = copy.deepcopy(row[key])
        validated.append(normalized)
        used_ids.add(cid); used_parents.add(parent); used_sources.append((a, b))
    return validated


def operation_digest(row):
    return digest({k: row.get(k) for k in ('id', 'kind', 'segment_index', 'start_frame', 'frame_count',
                    'source_scene_id', 'source_start', 'visual_subject_role', 'face_box', 'crop_center')})


def compile_direction(plan, scenes, commands, frame_counts, source_duration):
    """Create a persistent contract from explicit source review and native frame clock."""
    if not _sha(plan.get('source_sha256')):
        raise ValueError('missing_source_sha256')
    if not isinstance(commands, list) or not all(isinstance(row, dict) and isinstance(row.get('source_scene_id'), str) for row in commands):
        raise ValueError('invalid_commands')
    indexed = _scene_index(scenes, source_duration)
    excluded = {str(r['id']) for r in scenes if r.get('excluded') or r.get('black_frame')}
    if any(row['source_scene_id'] in excluded for row in commands):
        raise ValueError('excluded_source_scene')
    bound = [indexed[sid] for sid in sorted({r.get('source_scene_id') for r in commands}) if sid in indexed]
    validated = _validate(plan, frame_counts, source_duration, commands, bound)
    return {'version': VERSION, 'source_sha256': plan['source_sha256'],
            'audio_contract_sha256': audio_contract(plan), 'frame_counts': list(frame_counts),
            'source_scenes': bound, 'commands': copy.deepcopy(commands),
            'validated_commands_sha256': digest(validated)}


def validate_direction(plan, frame_counts, source_duration, source_sha, current_scenes):
    """Reject stale or malformed explicit directions; legacy plans remain untouched."""
    direction = plan.get('editorial_direction_v21')
    if direction is None:
        return []
    if not isinstance(direction, dict) or direction.get('version') != VERSION:
        raise ValueError('invalid_editorial_direction_version')
    if not _sha(source_sha) or source_sha != plan.get('source_sha256') or source_sha != direction.get('source_sha256'):
        raise ValueError('editorial_source_mismatch')
    if direction.get('audio_contract_sha256') != audio_contract(plan) or direction.get('frame_counts') != list(frame_counts):
        raise ValueError('stale_editorial_direction')
    actual = _scene_index(current_scenes, source_duration)
    bound = direction.get('source_scenes')
    if not isinstance(bound, list) or any(not isinstance(row, dict) or actual.get(row.get('id')) != row for row in bound):
        raise ValueError('stale_editorial_scene_boundaries')
    rows = _validate(plan, frame_counts, source_duration, direction.get('commands'), bound)
    if direction.get('validated_commands_sha256') != digest(rows):
        raise ValueError('editorial_command_integrity_mismatch')
    return rows


def splice_graph(parent, frame_total, start, count, alternate_label):
    """Use native 30fps frame clock. No audio filters or timeline rescaling."""
    if not 0 <= start < start+count <= frame_total:
        raise ValueError('invalid_splice')
    base, out = f'v{parent}', f'edv{parent}'
    if start == 0 and count == frame_total:
        # Consume the original branch to avoid an unconnected output.
        return [f'[{base}]nullsink', f'[{alternate_label}]settb=1/30,setpts=N[{out}]'], out
    filters, pieces = [], []
    tail = start+count
    before_label, after_label = base, base
    if start and tail < frame_total:
        before_label, after_label = f'edpre{parent}', f'edpost{parent}'
        filters.append(f'[{base}]split=2[{before_label}][{after_label}]')
    if start:
        tag = f'edhead{parent}'
        filters.append(f'[{before_label}]trim=end_frame={start},settb=1/30,setpts=N[{tag}]')
        pieces.append(tag)
    pieces.append(alternate_label)
    if tail < frame_total:
        tag = f'edtail{parent}'
        filters.append(f'[{after_label}]trim=start_frame={tail}:end_frame={frame_total},settb=1/30,setpts=N[{tag}]')
        pieces.append(tag)
    filters.append(''.join(f'[{p}]' for p in pieces)+f'concat=n={len(pieces)}:v=1:a=0,settb=1/30,setpts=N[{out}]')
    return filters, out


def propose_adjacent_cuts(plan, scenes, frame_counts):
    """Bounded review suggestions only; not a claim of silent reaction footage.

    J: keep previous picture briefly after next audio starts. L: show next
    picture before its audio begins. Use only unused handles on cached shots.
    """
    index = _scene_index(scenes, _num(plan['source_duration']))
    segments = plan.get('segments') or []
    if len(segments) != len(frame_counts) or any(_transition(seg) for seg in segments):
        return []
    out = []
    for i, seg in enumerate(segments):
        if len(out) >= 12:
            break
        if _num(seg.get('playback_speed', 1)) != 1 or _transition(seg) or (i+1 < len(segments) and _transition(segments[i+1])):
            continue
        for kind, j in [('j_cut', i-1), ('l_cut', i+1)]:
            if not 0 <= j < len(segments):
                continue
            other = segments[j]; sid = str(other.get('source_id')); shot = index.get(sid)
            if not shot:
                continue
            avail = shot['end']-_num(other['source_out']) if kind=='j_cut' else _num(other['source_in'])-shot['start']
            count = min(24, int(math.floor(avail*FPS+1e-8)), frame_counts[i]//3)
            if count < 9:
                continue
            a = _num(other['source_out']) if kind=='j_cut' else _num(other['source_in'])-count/FPS
            if any(_overlaps(a,a+count/FPS,_num(s['source_in']),_num(s['source_out'])) for s in segments):
                continue
            out.append({'id': f'{kind}-{i}', 'kind':kind, 'segment_index':i,
                        'start_frame':0 if kind=='j_cut' else frame_counts[i]-count,
                        'frame_count':count,'source_scene_id':sid,'source_start':a,
                        'visual_subject_role':None,'evidence':{'status':'REVIEW_REQUIRED'},
                        'note':'Inspect exact source handle; confirm visible subject, dialogue safety and continuity.'})
    return out


def propose_visual_candidates(plan, scenes, events, frame_counts, *, limit=12):
    """Retrieve unused shots in retained events, not claimed reaction semantics.

    Representative face boxes are hints for reviewing the exact source window.
    No generated command is executable until independent source review binds it.
    """
    if len(plan.get('segments') or []) != len(frame_counts):
        raise ValueError('invalid_native_frame_counts')
    if any(_transition(seg) for seg in plan['segments']):
        return []
    indexed = _scene_index(scenes, _num(plan['source_duration']))
    by_id = {str(row['id']): row for row in scenes}
    event_shots = {str(row.get('id')): [str(x) for x in row.get('shot_ids') or []]
                   for row in events if isinstance(row, dict)}
    proposals = []
    for i, seg in enumerate(plan['segments']):
        if _num(seg.get('playback_speed', 1)) != 1 or frame_counts[i] < 45:
            continue
        count = min(36, frame_counts[i]//4)
        first = (frame_counts[i]-count)//2
        if i==0 and first < 45:
            continue  # Do not automatically suggest a replacement of the initial hook.
        for sid in event_shots.get(str(seg.get('event_id')), []):
            scene = indexed.get(sid); raw = by_id.get(sid)
            if not scene or raw.get('excluded') or raw.get('black_frame') or sid == str(seg.get('source_id')):
                continue
            if scene['end']-scene['start'] < count/FPS:
                continue
            start = (scene['start']+scene['end']-count/FPS)/2
            if any(_overlaps(start,start+count/FPS,_num(s['source_in']),_num(s['source_out'])) for s in plan['segments']):
                continue
            candidates = []
            for box in [raw.get('face_box'), *(raw.get('subject_detections') or [])]:
                try:
                    candidates.append(_box(box))
                except ValueError:
                    pass
            face = candidates[0] if candidates else None
            proposal = {'id':f'visual-{i}-{sid}', 'kind':'reaction' if face else 'semantic_insert',
                        'segment_index':i,'start_frame':first,'frame_count':count,
                        'source_scene_id':sid,'source_start':start,
                        'visual_subject_role':'listener_reaction' if face else 'action_or_object',
                        'face_box':face,'crop_center':None if face else [raw.get('reframe_center_x',.5),raw.get('reframe_center_y',.5)],
                        'evidence':{'status':'REVIEW_REQUIRED'},
                        'retrieval_evidence':{'event_id':seg.get('event_id'), 'same_cached_event':True,
                                              'representative_frame':raw.get('representative_frame'),
                                              'semantic_relation':'NOT_CONFIRMED'},
                        'note':'Inspect exact source interval, confirm semantic relevance and no misleading lip-sync.'}
            distance = abs(start-_num(seg['source_in']))
            proposals.append((distance, proposal))
    proposals.sort(key=lambda pair:(pair[0],pair[1]['id']))
    return [row for _,row in proposals[:max(0,min(24,int(limit)))]]
