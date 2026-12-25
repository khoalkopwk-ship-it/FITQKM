"""Native offline product mask editor. Open originals, trace foreground, erase gaps, review and approve."""
import argparse,csv,hashlib,json,os,tempfile
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps,ImageTk
import tkinter as tk
from tkinter import ttk,messagebox,filedialog
import numpy as np

EXT={'.jpg','.jpeg','.png','.webp','.bmp'}
FIELDS=['image','mask','sha256','mask_sha256','category','group','split','quality','annotation','polygon_200']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_rows(folder):
    p=Path(folder)/'labels.csv'
    if not p.exists():return {}
    with p.open(encoding='utf-8-sig',newline='') as f:return {r['image']:r for r in csv.DictReader(f)}
def group_map(audit):
    if not audit:return {}
    with Path(audit).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    parents={r['id']:r['id'] for r in rows}
    def find(x):
        while parents[x]!=x:x=parents[x]
        return x
    for r in rows:
        for other in (r.get('near_duplicate_of','')+';'+r.get('duplicate_of','')).split(';'):
            if other in parents:parents[find(r['id'])]=find(other)
    return {r['input']:find(r['id']) for r in rows}
def import_mask_file(path, target_size, threshold=200):
    """Import a white-foreground/black-background candidate, never save automatically."""
    with Image.open(path) as source:
        im=ImageOps.exif_transpose(source)
        original=im.size
        if abs((original[0]/original[1])/(target_size[0]/target_size[1])-1)>.01:
            raise ValueError(f'Tỷ lệ ảnh mask {original} khác ảnh gốc {target_size}. Không tự kéo giãn hoặc cắt ảnh.')
        a=np.asarray(im.convert('L'))
        # White foreground: a high cutoff suppresses gray artifacts from external image tools.
        binary=Image.fromarray(np.where(a>=threshold,255,0).astype(np.uint8))
        if binary.size!=target_size:
            binary=binary.resize(target_size,Image.Resampling.NEAREST)
        pixels=np.asarray(binary)
        border=np.concatenate((pixels[0,:],pixels[-1,:],pixels[:,0],pixels[:,-1]))
        if (border>0).mean()>.5:
            raise ValueError('Nền viền ảnh chủ yếu trắng; cần mask áo trắng trên nền đen, không phải ảnh sản phẩm hoặc mask đảo màu.')
        coverage=pixels.mean()/255
        if not .005<coverage<.97:
            raise ValueError('Mask rỗng hoặc phủ gần toàn ảnh. Cần nền đen, áo trắng.')
        return binary,original,coverage

def load_registered_mask(p,folder,row,size):
    """Reject stale or invalid files explicitly rather than silently drawing a blank mask."""
    m=Path(folder)/row['mask']
    if not m.is_file():raise ValueError('Không tìm thấy file mask.')
    if sha(p)!=row['sha256']:raise ValueError('SHA-256 ảnh gốc không khớp labels.csv.')
    if sha(m)!=row['mask_sha256']:raise ValueError('SHA-256 mask không khớp labels.csv. Dùng Nhập mask để kiểm tra lại.')
    with Image.open(m) as im:
        if im.size!=size:raise ValueError(f'Mask {im.size} khác ảnh gốc {size}.')
        mask=im.convert('L').copy()
    if not np.isin(np.asarray(mask),[0,255]).all():raise ValueError('Mask đã lưu không phải nhị phân.')
    return mask

def save_label(root,folder,relative,mask,group,split,approve,rows,annotation="manual_desktop_review"):
    root,folder=Path(root).resolve(),Path(folder).resolve();p=(root/relative).resolve()
    if root not in p.parents or root==folder or root in folder.parents or folder in root.parents:raise ValueError('Thư mục ảnh và nhãn phải tách biệt.')
    with Image.open(p) as im:size=ImageOps.exif_transpose(im).size
    if mask.size!=size:raise ValueError('Mask sai kích thước.')
    a=np.asarray(mask.convert('L'))
    if not np.isin(a,[0,255]).all() or not .005<(a>0).mean()<.97:raise ValueError('Mask phải nhị phân, không rỗng hoặc phủ toàn ảnh.')
    if split not in ('train','val','test') or not group.strip():raise ValueError('Phải chọn split và mã nhóm sản phẩm.')
    for r in rows.values():
        if r['image']!=relative and r['group']==group and r['split']!=split:raise ValueError('Nhóm sản phẩm đã nằm ở tập khác; không được rò rỉ dữ liệu.')
    folder.mkdir(parents=True,exist_ok=True);target=folder/'products_gt'/Path(relative).with_suffix('.png');target.parent.mkdir(parents=True,exist_ok=True)
    # Do not alias two source extensions onto the same mask.
    relmask=target.relative_to(folder).as_posix()
    if any(r['image']!=relative and r['mask']==relmask for r in rows.values()):raise ValueError('Hai ảnh trùng đường dẫn mask.')
    temp=target.with_suffix('.tmp.png');mask.convert('L').save(temp);os.replace(temp,target)
    row={'image':relative,'mask':relmask,'sha256':sha(p),'mask_sha256':sha(target),'category':Path(relative).parts[0] if '/' in relative else 'unclassified','group':group,'split':split,'quality':'approved' if approve else 'draft','annotation':annotation,'polygon_200':''}
    rows[relative]=row;temp=folder/'labels.tmp.csv'
    with temp.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=FIELDS,extrasaction='ignore');w.writeheader();w.writerows(rows.values())
    os.replace(temp,folder/'labels.csv');return row

class Labeler(tk.Tk):
    def __init__(self,root,folder,audit=None):
        super().__init__();self.root=Path(root).resolve();self.folder=Path(folder).resolve()
        if self.root==self.folder or self.root in self.folder.parents or self.folder in self.root.parents:raise ValueError('Thư mục ảnh và nhãn phải tách biệt.')
        self.rows=read_rows(folder);self.groups=group_map(audit);self.paths=[p.relative_to(self.root).as_posix() for p in sorted(self.root.rglob('*')) if p.is_file() and p.suffix.lower() in EXT and 'bo_suit' not in p.relative_to(self.root).as_posix().lower()];self.index=0;self.dirty=False;self.points=[];self.undo=[];self.photo=None;self.zoom=1.;self.pan=(0.,0.);self.drag=None
        if not self.paths:raise ValueError('Không có ảnh sản phẩm.')
        self.title('FITQKM | Product Ground Truth');self.geometry('1180x800');self.minsize(850,600);self.protocol('WM_DELETE_WINDOW',self.close)
        top=ttk.Frame(self,padding=8);top.pack(fill='x');self.info=tk.StringVar();ttk.Label(top,textvariable=self.info).pack(side='left');ttk.Button(top,text='Trước',command=lambda:self.move(-1)).pack(side='right');ttk.Button(top,text='Sau',command=lambda:self.move(1)).pack(side='right')
        tools=ttk.Frame(self,padding=8);tools.pack(fill='x');self.mode=tk.StringVar(value='add');ttk.Radiobutton(tools,text='Thêm vùng',variable=self.mode,value='add').pack(side='left');ttk.Radiobutton(tools,text='Xóa vùng',variable=self.mode,value='erase').pack(side='left');ttk.Button(tools,text='Đóng polygon',command=self.apply).pack(side='left',padx=5);ttk.Button(tools,text='Hoàn tác',command=self.back).pack(side='left');ttk.Button(tools,text='Xóa tất cả',command=self.reset).pack(side='left',padx=5);ttk.Button(tools,text="Fit",command=self.fit).pack(side="left",padx=3);ttk.Button(tools,text="+",command=lambda:self.change_zoom(1.25)).pack(side="left");ttk.Button(tools,text="−",command=lambda:self.change_zoom(.8)).pack(side="left");ttk.Button(tools,text='Nhập mask',command=self.import_external).pack(side='left',padx=5);self.overlay=tk.BooleanVar(value=True);ttk.Checkbutton(tools,text='Overlay',variable=self.overlay,command=self.draw).pack(side='left')
        self.canvas=tk.Canvas(self,bg='#e4e8e7',highlightthickness=0);self.canvas.pack(fill='both',expand=True,padx=8);self.canvas.bind('<Configure>',lambda e:self.draw());self.canvas.bind('<Button-1>',self.click);self.canvas.bind('<Button-3>',lambda e:self.remove_point());self.canvas.bind('<MouseWheel>',lambda e:self.change_zoom(1.25 if e.delta>0 else .8));self.canvas.bind('<Button-4>',lambda e:self.change_zoom(1.25));self.canvas.bind('<Button-5>',lambda e:self.change_zoom(.8));self.canvas.bind('<ButtonPress-2>',self.pan_start);self.canvas.bind('<B2-Motion>',self.pan_move);self.bind('<Return>',lambda e:self.apply());self.bind('<Control-z>',lambda e:self.back())
        bar=ttk.Frame(self,padding=8);bar.pack(fill='x');ttk.Label(bar,text='Group/SKU').pack(side='left');self.group=tk.StringVar();ttk.Entry(bar,textvariable=self.group,width=24).pack(side='left',padx=5);ttk.Label(bar,text='Split').pack(side='left');self.split=tk.StringVar(value='train');ttk.Combobox(bar,textvariable=self.split,values=['train','val','test'],state='readonly',width=7).pack(side='left',padx=5);ttk.Button(bar,text='Lưu nháp',command=lambda:self.save(False)).pack(side='right');ttk.Button(bar,text='Duyệt mask',command=lambda:self.save(True)).pack(side='right',padx=5)
        ttk.Label(self,text='Bấm từng điểm trên viền → Enter. Chọn Xóa vùng để loại khe tay/nền. Chuột phải xóa điểm cuối. Cuộn để zoom, giữ chuột giữa để kéo ảnh; kiểm tra biên trước khi duyệt.',wraplength=1050).pack(padx=8,pady=5);self.load()
    def load(self):
        rel=self.paths[self.index];p=self.root/rel
        with Image.open(p) as im:self.im=ImageOps.exif_transpose(im).convert('RGB')
        r=self.rows.get(rel);self.mask=Image.new('L',self.im.size);warning=''
        self.annotation='external_mask_human_review' if r and r.get('annotation')=='external_mask_human_review' else 'manual_desktop_review'
        if r:
            try:self.mask=load_registered_mask(p,self.folder,r,self.im.size)
            except Exception as e:warning=f' | Lỗi mask: {e}'
        self.group.set(r['group'] if r else self.groups.get(rel,sha(p)[:16]));self.split.set(r['split'] if r else 'train');self.points=[];self.undo=[];self.dirty=False;self.zoom=1.;self.pan=(0.,0.);self.info.set(f'{self.index+1}/{len(self.paths)} | {rel} | {r["quality"] if r else "chưa có nhãn"}{warning}');self.draw()
    def import_external(self):
        if self.points and not messagebox.askyesno('Polygon','Bỏ polygon chưa đóng để nhập mask?',parent=self):return
        path=filedialog.askopenfilename(parent=self,title='Chọn ảnh mask trắng trên nền đen',filetypes=[('Ảnh mask','*.png *.jpg *.jpeg *.webp *.bmp'),('Tất cả','*.*')])
        if not path:return
        try:mask,original,coverage=import_mask_file(path,self.im.size)
        except Exception as e:
            messagebox.showerror('Không nhập được mask',str(e),parent=self);return
        if not messagebox.askyesno('Nhập mask',f'Mask {original[0]} × {original[1]} → {self.im.width} × {self.im.height}.\nVùng trắng: {coverage:.1%}.\nChỉ đổi kích thước, không tự căn chỉnh đường viền.\nThay vùng mask đang chỉnh? Chưa ghi đè file đã lưu.',parent=self):return
        self.remember();self.mask=mask;self.annotation="external_mask_human_review";self.points=[];self.dirty=True;self.overlay.set(True)
        self.info.set(f'{self.index+1}/{len(self.paths)} | {self.paths[self.index]} | Mask nhập ngoài - chưa lưu')
        self.draw()
    def draw(self):
        if not hasattr(self,'im'):return
        cw,ch=max(1,self.canvas.winfo_width()),max(1,self.canvas.winfo_height());w,h=self.im.size;self.scale=min(cw/w,ch/h)*self.zoom;nw,nh=max(1,round(w*self.scale)),max(1,round(h*self.scale));self.offset=((cw-nw)//2+self.pan[0],(ch-nh)//2+self.pan[1])
        im=self.im.resize((nw,nh),Image.Resampling.LANCZOS)
        if self.overlay.get():m=self.mask.resize((nw,nh),Image.Resampling.NEAREST);im=Image.blend(im,Image.composite(Image.new('RGB',im.size,'#22d67a'),im,m),.42)
        self.photo=ImageTk.PhotoImage(im,master=self.canvas);self.canvas.delete('all');self.canvas.create_image(*self.offset,image=self.photo,anchor='nw');pts=[(self.offset[0]+x*self.scale,self.offset[1]+y*self.scale) for x,y in self.points]
        if len(pts)>1:self.canvas.create_line(*[v for pt in pts for v in pt],fill='#f6bf36',width=2)
        for x,y in pts:self.canvas.create_oval(x-3,y-3,x+3,y+3,fill='#f6bf36',outline='black')
    def fit(self):self.zoom=1.;self.pan=(0.,0.);self.draw()
    def change_zoom(self,factor):self.zoom=max(1.,min(4.,self.zoom*factor));self.draw()
    def pan_start(self,e):self.drag=(e.x,e.y,*self.pan)
    def pan_move(self,e):
        if self.drag:self.pan=(self.drag[2]+e.x-self.drag[0],self.drag[3]+e.y-self.drag[1]);self.draw()
    def click(self,e):
        x,y=(e.x-self.offset[0])/self.scale,(e.y-self.offset[1])/self.scale
        if 0<=x<self.im.width and 0<=y<self.im.height:self.points.append((round(x),round(y)));self.draw()
    def remove_point(self):
        if self.points:self.points.pop();self.draw()
    def remember(self):self.undo=(self.undo+[(self.mask.copy(),self.annotation)])[-6:]
    def apply(self):
        if len(self.points)<3:return
        self.remember();ImageDraw.Draw(self.mask).polygon(self.points,fill=255 if self.mode.get()=='add' else 0);self.points=[];self.dirty=True;self.draw()
    def back(self):
        if self.points:self.remove_point()
        elif self.undo:self.mask,self.annotation=self.undo.pop();self.dirty=True;self.draw()
    def reset(self):self.remember();self.mask=Image.new('L',self.im.size);self.annotation='manual_desktop_review';self.points=[];self.dirty=True;self.draw()
    def save(self,approve):
        if self.points:messagebox.showwarning('Polygon','Đóng polygon trước khi lưu.',parent=self);return
        if approve and not messagebox.askyesno('Duyệt','Bạn đã kiểm tra cổ, biên tay, khe tay-thân, gấu và nền ở toàn bộ ảnh?',parent=self):return
        try:r=save_label(self.root,self.folder,self.paths[self.index],self.mask,self.group.get().strip(),self.split.get(),approve,self.rows,self.annotation);self.dirty=False;self.info.set(f'{self.paths[self.index]} | {r["quality"]}')
        except Exception as e:messagebox.showerror('Không lưu được',str(e),parent=self)
    def can_leave(self):return not (self.dirty or self.points) or messagebox.askyesno('Chưa lưu','Bỏ thay đổi chưa lưu?',parent=self)
    def move(self,d):
        j=max(0,min(len(self.paths)-1,self.index+d))
        if j!=self.index and self.can_leave():self.index=j;self.load()
    def close(self):
        if self.can_leave():self.destroy()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--labels-dir',type=Path,required=True);p.add_argument('--audit-manifest',type=Path);a=p.parse_args();Labeler(a.input,a.labels_dir,a.audit_manifest).mainloop()
