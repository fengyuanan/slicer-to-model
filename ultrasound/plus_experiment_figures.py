"""Figures for the PLUS B1 calibration and B2 tracked forearm experiment."""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

from core.io import read_json, write_image
from ultrasound.plus_alignment import read_pair

INK, BLUE, AMBER, GREEN = '#102a43', '#2563a4', '#c45329', '#007963'
NIGHT = '#081728'
plt.rcParams.update({'font.family': ['Microsoft YaHei', 'DejaVu Sans'], 'axes.unicode_minus': False,
                     'text.color': INK, 'axes.labelcolor': INK, 'axes.titleweight': 'bold',
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#bdcad5',
                     'xtick.color': INK, 'ytick.color': INK, 'font.size': 11})


def unit(x):
    return x/np.linalg.norm(x)


def render_layers(gray, support, origin, basis, shape):
    # 输入数组以 ZYX 排列，基向量按输出轴给出在 Tracker XYZ 下的毫米方向。
    matrix = np.array(basis).T[::-1]
    offset = origin[::-1] - matrix @ ((np.array(shape)-1)/2)
    return ndi.affine_transform(np.where(support, gray, 0), matrix, offset, output_shape=shape,
                                order=1, prefilter=False)


def overlay(ver, par):
    # Equal grey levels sum to white, single views stay cyan / magenta.
    return np.clip(np.stack((par, ver, (par+ver)*0.5), axis=-1)/135, 0, 1)


def example(folder, row, out):
    ref, v, p, vs, ps = read_pair(folder)
    with np.load(folder / 'par_frames.npz') as data:
        matrices = data['image_to_tracker']
    mat = matrices[len(matrices)//2]
    horizontal = unit(mat[:3, 0])
    depth = unit(mat[:3, 1])
    normal = unit(np.cross(horizontal, depth))
    center = (mat @ [319.5, 239.5, 0, 1])[:3] - ref.GetOrigin()
    delta = np.array([row[k+'_mm'] for k in ('dx','dy','dz')])
    # 平移采样 Ver 时禁止周期回绕。掩膜与灰度一起平移，保留输出原点。
    shifted = ndi.shift(v, -delta[::-1], order=0)
    valid = ndi.shift(vs, -delta[::-1], order=0)
    write_image(out/'ver_registered.mha', np.where(valid, shifted, 0), ref)
    write_image(out/'ver_registered_support.mha', valid.astype('uint8'), ref)
    basis = [normal, depth, horizontal]
    def plane(image, mask):
        return render_layers(image, mask, center, basis, (1, 114, 146))[0]
    sv, sp, sz = plane(v, vs), plane(p, ps), plane(shifted, valid)
    # 视角由两段实拍的探头位置决定；三个投影在同一物理空间内。
    with np.load(folder / 'ver_frames.npz') as data:
        track = (data['image_to_tracker'] @ [319.5, 239.5, 0, 1])[:, :3]
    length_axis = unit(track[-1]-track[0])
    side = unit(np.cross(length_axis, depth))
    down = unit(np.cross(side, length_axis))
    origin = np.array(ndi.center_of_mass(vs | ps))[::-1]
    mip = []
    for angle in np.deg2rad([24, 108]):
        y = np.cos(angle)*down + np.sin(angle)*side
        axes = [np.cross(length_axis, y), y, length_axis]
        mip.append([render_layers(a, m, origin, axes, (230, 220, 300)).max(axis=0)
                    for a, m in [(v, vs), (p, ps)]])
    fig = plt.figure(figsize=(14, 8.7), facecolor=NIGHT)
    fig.text(.036, .935, 'UCL   /   前臂双方向三维重建', color='white', fontsize=22, weight='bold')
    fig.text(.965, .94, f"{row['pair']}    •    Ver {row['ver_frames']} 帧    /    Par {row['par_frames']} 帧    •    {row['plane_angle_deg']:.1f}°", ha='right', color='#c3dbe9', fontsize=12)
    fig.text(.036, .89, '上排：原始跟踪坐标下的三维最大强度投影，横、纵两体独立重建。下排：取纵扫中帧所在物理平面，观察同一位置。', color='#b2cfe0')
    for i, (title, image) in enumerate(zip(['横扫  Ver', '纵扫  Par', '两体叠加', '旋转 84° 观察'],
                                         [*mip[0], overlay(*mip[0]), overlay(*mip[1])])):
        ax = fig.add_axes([.033+i*.239,.523,.222,.29])
        ax.imshow(image, cmap='gray', vmin=0, vmax=135, interpolation='bilinear')
        ax.set_title(title, color='white', pad=9)
        ax.axis('off')
        ax.plot([14, 64], [201]*2, color='white', lw=2)
        ax.text(39, 191, '50 mm', ha='center', color='white', fontsize=9)
    for i, (title, image) in enumerate(zip(['横扫重切片', '纵扫重切片', '平移前', '平移后'],
                                         [sv, sp, overlay(sv, sp), overlay(sz, sp)])):
        ax = fig.add_axes([.033+i*.239,.151,.222,.29])
        ax.imshow(image, cmap='gray', vmin=0, vmax=135, interpolation='bilinear')
        ax.set_title(title, color='white', pad=9)
        ax.axis('off')
        ax.plot([8, 28], [105]*2, color='white', lw=2)
        ax.text(18, 99, '20 mm', ha='center', color='white', fontsize=9)
    fig.text(.036, .089, '青绿 = 横扫', color='#38f3a5', weight='bold')
    fig.text(.147, .089, '玫红 = 纵扫', color='#ff73ad', weight='bold')
    fig.text(.26, .089, '灰白表示两路亮度接近；投影会叠加不同深度的回声，不能据此推断解剖边界重合。', color='#c5dbe8')
    fig.text(.036, .043, f"固定样例   /   1 mm 各向同性网格   •   重叠 {row['overlap_voxels']:,} 体素   •   留出区灰度 MAE  {row['mae_before']:.2f} → {row['mae_after']:.2f}   •   未填洞", color='white', fontsize=11)
    fig.savefig(out/'reconstruction.png', dpi=144)
    plt.close(fig)

def error_plot(report, b1, out):
    root = ET.parse(next(b1.glob('*.Calibration.results.xml')))
    e = [float(p.get('ErrorMm')) for p in root.findall('.//ValidationData/Frame/ReprojectionError3DList/ReprojectionError3D')]
    values = np.array(e)
    all_rows = report['rows']
    rows = [r for r in all_rows if r['status'] == 'evaluated']
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.3))
    fig.subplots_adjust(left=.06, right=.98, bottom=.25, top=.73, wspace=.32)
    fig.text(.046, .88, 'PLUS   /   标定与双方向对齐验证', fontsize=21, weight='bold')
    fig.text(.046, .804, f'B1   fCal 2.0 验证序列    •    B2   UCL 前臂  {len(rows)} / {len(all_rows)} 对纳入留出区评估，每对等权', fontsize=11, color='#506b80')
    ax = axes[0]
    ax.hist(values, bins=np.arange(0,1.61,.1), color=BLUE, edgecolor='white')
    ax.axvline(np.sqrt(np.mean(values**2)), color=AMBER, lw=2, ls='--')
    ax.text(.96,.88, f'RMS   {np.sqrt(np.mean(values**2)):.3f} mm', transform=ax.transAxes, ha='right', color=AMBER, weight='bold')
    ax.set(title=f'A    三维重投影误差  ·  全部 {len(e)} 点', xlabel='误差 (mm)', ylabel='点数')
    ax = axes[1]
    for t,c in zip('LCS',[BLUE,GREEN,AMBER]):
        pairs = [r for r in rows if r['trajectory']==t]
        ax.scatter([r['mae_before'] for r in pairs], [r['mae_after'] for r in pairs],
                   s=25, alpha=.78, color=c, label=t, linewidth=0)
    low,high = ax.get_xlim()
    low,high = min(low,ax.get_ylim()[0]),max(high,ax.get_ylim()[1])
    ax.plot([low,high],[low,high], color='#657d91',lw=1.1,ls='--',zorder=-1)
    ax.set(title='B    留出区灰度误差  ·  每点一对', xlim=(low,high), ylim=(low,high),
           xlabel='平移前 MAE', ylabel='平移后 MAE')
    ax.legend(loc='upper left', ncol=3, handletextpad=.1, columnspacing=.5, frameon=False)
    ax = axes[2]
    for i,(t,c) in enumerate(zip('LCS',[BLUE,GREEN,AMBER])):
        vals = [r['split_difference_mm'] for r in rows if r['trajectory']==t and 'split_difference_mm' in r]
        if not vals:
            continue
        ax.scatter(i+np.random.default_rng(i).uniform(-.18,.18,len(vals)),vals,s=17, color=c,alpha=.62,linewidth=0)
        ax.plot([i-.25,i+.25],[np.median(vals)]*2, color=INK, lw=2.5)
    ax.set(xticks=[0,1,2],xticklabels=['直线 L','C 形','S 形'], xlim=(-.5,2.5),ylim=(0,16.5),
           title='C    两区最佳位移之差',ylabel='位移向量差的长度 (mm)')
    for ax in axes:
        ax.grid(axis='y',lw=.65,alpha=.24)
        ax.set_axisbelow(True)
        ax.title.set_fontsize(12)
    fig.text(.047,.072,'B  虚线下方表示灰度误差降低。    C  黑线为中位数；两区域各自估计平移，差异反映局部一致性，不能替代独立标志点误差。',fontsize=10.6)
    for ext in ('png','pdf'):
        fig.savefig(out/('validation.'+ext),dpi=185)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--b1', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('outputs/ultrasound/main-b1-b2'))
    parser.add_argument('--pair', default='000_L_L')
    parser.add_argument('--only', choices=['volume','metrics'])
    args = parser.parse_args()
    report = read_json(args.out/'alignment.json')
    if args.only != 'metrics':
        row = next(r for r in report['rows'] if r['pair']==args.pair)
        example(Path(report['source'])/args.pair, row, args.out)
    if args.only != 'volume':
        error_plot(report, args.b1, args.out)


if __name__ == '__main__':
    main()
