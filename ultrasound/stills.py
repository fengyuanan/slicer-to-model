"""按人工确认的匿名清单复核单患者截图。组内编号只用于查图，不表示空间次序。"""
import re

import h5py
import numpy as np
from PIL import Image
import torch

from core.io import digest, read_json
from .nodule import MODEL_REPO, MODEL_REVISION, THRESHOLD, load_model, predict_batch
from .review import save_review_image, write_review


def read_crops(group, paths):
    h, w = group['shape_yx']
    x0, y0, x1, y1 = group['crop_xyxy']
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError('裁剪框超出原图范围')
    crops = {}
    for fid, row in enumerate(group['frames'], 1):
        if row['kind'] not in ('bmode', 'calipers', 'cursor', 'color'):
            raise ValueError('需先确认灰阶、测量标记、光标或彩色叠加类型')
        with Image.open(paths[row['sha256']]) as image:
            if image.size != (w, h):
                raise ValueError('原图尺寸与已核对的裁剪框不匹配')
            crops[fid] = image.crop((x0, y0, x1, y1)).convert('RGB')
    return crops


@torch.inference_mode()
def review_stills(selection, directory, weights, out):
    plan = read_json(selection)
    case = plan['case_id']
    if not re.fullmatch(r'external-[0-9]+', case):
        raise ValueError('病例使用 external-数字 匿名编号')
    # 只按文件摘要定位，输出中不写入患者目录、原始文件名或设备信息。
    hashes = [r['sha256'] for g in plan['groups'] for r in g['frames']]
    paths = {digest(p): p for p in directory.rglob('*.jfif')}
    if not hashes or len(set(hashes)) != len(hashes) or not set(hashes) <= paths.keys():
        raise ValueError('截图缺失、重复或内容与清单不符')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, side = load_model(weights, device)
    source = digest(selection)
    meta = dict(source_sha256=source, label='nodule', first_valid_row=0, threshold=THRESHOLD,
                source=f'{MODEL_REPO}/{weights.name}', model_revision=MODEL_REVISION, weights_sha256=digest(weights),
                training_set='TN3K', validation_status='unreviewed_model_prediction', scope='external_2d_only')
    out.mkdir(parents=True, exist_ok=False)
    groups, rows = [], []
    for gid, group in enumerate(plan['groups'], 1):
        visit = group['visit']
        title = {'pre': '术前', 'post': '术后'}[visit]
        folder = out / f'{case}-{visit}-{gid}'
        crops = read_crops(group, paths)
        folder.mkdir()
        kinds = {i: row['kind'] for i, row in enumerate(group['frames'], 1)}
        ids = [i for i in kinds if kinds[i] != 'color']
        eligible = [i for i in kinds if kinds[i] == 'bmode']
        probabilities = {}
        for start in range(0, len(ids), 8):
            batch = ids[start:start+8]
            images = np.stack([np.asarray(crops[i].convert('L')) for i in batch])
            probabilities.update(zip(batch, predict_batch(model, images, side, device), strict=True))

        pred = folder / 'predictions.h5'
        if ids:
            with h5py.File(pred, 'w') as dest:
                # sweep_id 只用作组键；不合成时间戳、位姿和间距。
                dest.attrs.update(**meta, sweep_id=gid, crop_xyxy=group['crop_xyxy'], visit=visit)
                dest['frame_id'] = ids
                dest['evaluation_frame_id'] = np.asarray(eligible, dtype=np.int64)
                dest.create_dataset('probability', data=np.stack(list(probabilities.values())), compression='lzf')
        entries = []
        for i, crop in crops.items():
            path = folder / f'{i}.png'
            mask = probabilities[i] >= THRESHOLD if i in probabilities else None
            count = save_review_image(path, np.asarray(crop), mask)
            entry = dict(frame_id=i, split='external', kind=kinds[i], image=path.relative_to(out).as_posix(),
                         image_sha256=group['frames'][i-1]['sha256'], pixels=count)
            entries.append(entry)
            rows.append(dict(case_id=case, visit=visit, group_id=gid, **entry, crop_xyxy=group['crop_xyxy'],
                             evaluation_eligible=i in eligible, threshold=THRESHOLD if i in probabilities else None,
                             label_state='unreviewed'))
        groups.append(dict(file=folder.name, title=title, sweep_id=gid, source_sha256=source,
                           first_valid_row=0, shape_yx=crops[1].size[::-1], crop_xyxy=group['crop_xyxy'],
                           original_shape_yx=group['shape_yx'], frames=entries, threshold=THRESHOLD,
                           prediction_sha256=digest(pred) if ids else None, inferred=len(ids),
                           candidates=sum(bool(e['pixels']) for e in entries)))
        print(title, 'inferred', len(ids), 'candidates', groups[-1]['candidates'], 'unmarked', len(eligible))
    return write_review(out, rows, dict(mode='stills', case_id=case, selection_sha256=source, groups=groups,
                                        model=meta, side=side, device=device, torch_version=str(torch.__version__),
                                        training=False, spatial_order=None, independent_reference=None))
