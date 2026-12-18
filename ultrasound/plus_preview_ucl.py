"""Offline rotatable tracked ultrasound preview; no anatomical surface extraction."""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from core.io import read_json
from ultrasound.plus_alignment import read_pair
from ultrasound.plus_experiment_figures import render_layers, unit


def encode(a):
    stream = io.BytesIO()
    Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8)).save(stream, format='PNG')
    return base64.b64encode(stream.getvalue()).decode('ascii')


def build(out):
    report = read_json(out/'alignment.json')
    row = next(x for x in report['rows'] if x['pair'] == '000_L_L')
    folder = Path(report['source'])/row['pair']
    ref, v, p, vs, ps = read_pair(folder)
    with np.load(folder/'ver_frames.npz') as data:
        track = (data['image_to_tracker'] @ [319.5, 239.5, 0, 1])[:, :3]
    with np.load(folder/'par_frames.npz') as data:
        mats = data['image_to_tracker']
    t = mats[len(mats)//2]
    center = (t @ [319.5, 239.5, 0, 1])[:3] - ref.GetOrigin()
    delta = np.array([row[k+'_mm'] for k in ('dx','dy','dz')])
    a = unit(t[:3, 0])
    b = unit(t[:3, 1])
    n = unit(np.cross(a, b))
    h = unit(track[-1] - track[0])
    side = unit(np.cross(h, b))
    down = unit(np.cross(side, h))
    lo, hi = [], []
    for mask in (vs, ps):
        where = np.argwhere(mask)
        lo.append(where.min(0))
        hi.append(where.max(0))
    origin = ((np.min(lo, axis=0) + np.max(hi, axis=0))/2)[::-1]
    # 在固定体框旋转，所有通道沿相同视线投影。后续视角复用这一组采样。
    stacks = []
    for vol,mask,offset in [(v,vs,0),(v,vs,delta),(p,ps,0)]:
        stack = render_layers(vol, mask, origin+offset, [side,down,h], (248, 248, 340))
        stacks.append(np.clip(stack, 0, 255).astype(np.uint8))
    mip = []
    for d in range(0,180,5):
        angle = np.deg2rad(d)
        z, y = np.mgrid[-123.5:124:1,-123.5:124:1]
        iz = np.rint(z*np.cos(angle)+y*np.sin(angle)+123.5).astype(int)
        iy = np.rint(-z*np.sin(angle)+y*np.cos(angle)+123.5).astype(int)
        ok = (iz>=0) & (iy>=0) & (iz<248) & (iy<248)
        iz,iy=iz.clip(0,247),iy.clip(0,247)
        channels = []
        for stack in stacks:
            pixels=stack[iz,iy]
            pixels[~ok]=0
            channels.append(pixels.max(axis=0))
        mip.append(encode(np.stack(channels,-1)))
    slices = [render_layers(vol,mask,center+offset,[n,b,a],(61,126,160))
              for vol,mask,offset in [(v,vs,0),(v,vs,delta),(p,ps,0)]]
    planes = [encode(np.stack(channels,-1)) for channels in zip(*slices)]
    payload = dict(mip=mip, plane=planes)
    (out/'preview.html').write_text(HTML.replace('/*DATA*/', json.dumps(payload)), encoding='utf-8')
    print(len(mip),len(planes), (out/'preview.html').stat().st_size)


HTML = """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>UCL 前臂双向重建 · 000_L_L</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#07131f;color:#f2f7fb;font:15px/1.7 'Microsoft YaHei',sans-serif}main{max-width:1180px;margin:auto;padding:3vw}
header,nav,.controls,.sub{display:flex;align-items:center;gap:12px;flex-wrap:wrap}header,.controls,.sub{justify-content:space-between}
h1{font-size:clamp(22px,3vw,31px);margin:4px 0 12px;letter-spacing:.04em}small,.meta,.foot{color:#a8bdcf}small{letter-spacing:.16em}
nav{margin:14px 0 18px}button,select{border:1px solid #354c61;background:#122537;color:#edf6fe;padding:8px 15px;border-radius:7px;font:inherit;cursor:pointer}
button[aria-pressed=true]{background:#c6f2ed;color:#0a292c;border-color:#c6f2ed}select{margin-left:auto}
section{display:grid;grid-template-columns:1fr 1fr;gap:16px}article{background:#000;border:1px solid #293b4a;border-radius:10px;overflow:hidden}
h2{font-size:15px;background:#112334;margin:0;padding:10px 15px}canvas{display:block;width:100%;height:auto;touch-action:none;cursor:ew-resize}
.controls{background:#102232;margin:14px 0;padding:13px 18px;border-radius:9px}.controls input{flex:1;min-width:130px;accent-color:#7be2dc}output{width:82px;text-align:right;font-variant-numeric:tabular-nums}
.foot{font-size:13px;margin-top:20px;border-top:1px solid #263c4b;padding-top:13px}
@media(max-width:640px){section{grid-template-columns:1fr}select{margin:0}main{padding:5vw}}
</style><main><small>PLUS　 /　UCL FREEHAND US　 /　000_L_L</small>
<header><h1>前臂双方向三维重建</h1><div class="meta">左侧 · 直线扫查　210 + 220 帧　1 mm 网格</div></header>
<div class="sub"><div><b style="color:#48f2a4">● 横扫 Ver</b>　<b style="color:#ff80bb">● 纵扫 Par</b>　灰白：两路亮度接近</div><span class="meta">成像平面夹角 70.3°</span></div>
<nav><button id="rotate" aria-pressed="true">三维旋转</button><button id="slice" aria-pressed="false">逐层查看</button><button id="reset">复位</button>
<select id="channel" aria-label="显示方向"><option value="both">彩色叠加</option><option value="ver">仅横扫</option><option value="par">仅纵扫</option></select></nav>
<section><article><h2>原始跟踪位置</h2><canvas id="before"></canvas></article><article><h2>平移后 · 固定纵扫</h2><canvas id="after"></canvas></article></section>
<div class="controls"><span id="mode"></span><input id="slider" type="range" aria-label="角度或层位置"><output id="value"></output></div>
<div class="sub"><span id="hint" class="meta"></span><span>留出区 MAE　23.49 → 23.20</span></div>
<p class="foot">固定样例，非最佳案例。按住画面左右拖动，或移动滑块。三维视图使用最大强度投影，不同深度的回声可能叠在一起。重切片沿纵扫中间帧的法向移动，黑色可能表示无采样。平移仅是图像拟合结果，没有独立解剖标志点验证。数据：UCL Freehand US，Zenodo 7740734。</p>
</main><script>
const data=/*DATA*/;
const el=id=>document.getElementById(id);
const slider=el('slider');let kind='mip',generation=0;
function draw(){
 const n=++generation,i=+slider.value,m=kind==='mip',img=new Image();
 el('value').textContent=m?(i*5)+'°':(i-30)+' mm';
 img.onload=()=>{
 if(n!==generation)return;
 for(let k=0;k<2;k++){
 const c=el(k?'after':'before'),ctx=c.getContext('2d');
 c.width=img.width;c.height=img.height;ctx.save();
 if(m&&i>=36){ctx.scale(1,-1);ctx.translate(0,-img.height)}
 ctx.drawImage(img,0,0);ctx.restore();
 const a=ctx.getImageData(0,0,c.width,c.height),px=a.data;
 const ch=el('channel').value,gain=255/150;
 for(let j=0;j<px.length;j+=4){
 const v=px[j+k]*gain,p=px[j+2]*gain;
 if(ch==='both'){px[j]=p;px[j+1]=v;px[j+2]=(v+p)/2}
 else px[j]=px[j+1]=px[j+2]=ch==='ver'?v:p
 }
 ctx.putImageData(a,0,0);ctx.fillStyle='white';ctx.fillRect(9,c.height-10,m?50:20,1.5);ctx.font=m?'10px sans-serif':'6px sans-serif';ctx.fillText(m?'50 mm':'20 mm',9,c.height-14);
 }
 };
 img.src='data:image/png;base64,'+data[kind][m?i%36:i];
}
function show(k){
 kind=k;const m=k==='mip';
 el('rotate').setAttribute('aria-pressed',m);el('slice').setAttribute('aria-pressed',!m);
 el('mode').textContent=m?'旋转角度':'切层偏移';
 el('hint').textContent=m?'沿扫查长轴旋转，两侧同步显示。':'0 mm 为纵扫中间帧平面，正负值是沿法向的距离。';
 slider.min=0;slider.max=m?71:60;slider.value=m?5:30;draw()
}
el('rotate').onclick=()=>show('mip');el('slice').onclick=()=>show('plane');el('reset').onclick=()=>{el('channel').value='both';show(kind)};
slider.oninput=el('channel').onchange=draw;
for(const c of document.querySelectorAll('canvas')){
 let start,x;
 c.onpointerdown=e=>{c.setPointerCapture(e.pointerId);start=+slider.value;x=e.clientX};
 c.onpointermove=e=>{if(c.hasPointerCapture(e.pointerId)){let t=start+Math.round((e.clientX-x)*slider.max/c.clientWidth);slider.value=kind==='mip'?((t%72)+72)%72:t;draw()}}
}
show('mip')
</script></html>"""


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('outputs/ultrasound/main-b1-b2'))
    build(parser.parse_args().out)
