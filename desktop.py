"""FITQKM desktop entry point. Native Tkinter, no FastAPI or browser."""
import argparse
from pathlib import Path
import json
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
from processing import analyze_person, analyze_product, save_result, read_image

PRODUCT_METHODS = {"Tự động":"auto", "Flood Fill":"flood", "Lab + Flood Fill":"lab", "Lab + GrabCut":"grabcut", "Product U-Net (pilot)":"unet"}
RADII = {"Tự động":0, "Chi tiết (1)":1, "Cân bằng (2)":2, "Khử nhiễu mạnh (3)":3}
FILE_TYPES = [("Ảnh","*.jpg *.jpeg *.png *.webp *.bmp"),("Tất cả","*.*")]
BG = "#f3f5f3"

class ImagePanel(ttk.LabelFrame):
    def __init__(self, parent, title):
        super().__init__(parent, text=title, padding=5)
        self.canvas = tk.Canvas(self, bg="#e9eeeb", highlightthickness=0,
                                width=100, height=100)
        self.canvas.pack(fill="both",expand=True)
        self.image = None
        self.photo = None
        self.canvas.bind("<Configure>",self.draw)

    def show(self, arr=None):
        self.image = None if arr is None else Image.fromarray(arr)
        self.draw()

    def draw(self,event=None):
        c=self.canvas
        c.delete("all")
        if self.image is None:
            return
        im=self.image.copy()
        w,h=max(1,c.winfo_width()-8),max(1,c.winfo_height()-8)
        im.thumbnail((w,h),Image.Resampling.LANCZOS)
        if im.mode=="RGBA":
            base=Image.new("RGBA",im.size,"#dce3de")
            im=Image.alpha_composite(base,im).convert("RGB")
        self.photo=ImageTk.PhotoImage(im,master=c)
        c.create_image(c.winfo_width()//2,c.winfo_height()//2,image=self.photo)

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("FITQKM | Xử lý ảnh thử đồ")
        self.geometry("1240x800")
        self.minsize(880,620)
        self.configure(bg=BG)
        style=ttk.Style(self)
        if "clam" in style.theme_names(): style.theme_use("clam")
        style.configure("TFrame",background=BG)
        style.configure("TLabel",background=BG,foreground="#203a32")
        style.configure("TLabelframe",background=BG)
        style.configure("TLabelframe.Label",background=BG,foreground="#12483b")
        style.configure("TButton",padding=7)
        style.configure("Header.TLabel",font=("Segoe UI",20,"bold"))
        style.configure("Accent.TButton",background="#135d4f",foreground="white")
        style.map("Accent.TButton",background=[("active","#247a68"),("disabled","#9cb5ae")])
        self.jobs=queue.Queue()
        self.paths={"person":None,"product":None}
        self.mask_path=None
        self.product_weights=None
        self.product_gt=None
        self.results={}
        self.busy=False
        self.controls=[]
        self.panels={}
        header=ttk.Frame(self,padding=(16,12)); header.pack(fill="x")
        ttk.Label(header,text="FITQKM",style="Header.TLabel").pack(side="left")
        ttk.Label(header,text="   Phân vùng và tinh chỉnh ảnh").pack(side="left",padx=8)
        self.tabs=ttk.Notebook(self);self.tabs.pack(fill="both",expand=True,padx=14,pady=(0,8))
        self.build_page("person","Ảnh người mẫu",[("person","Ảnh gốc"),("raw","Mask ban đầu"),("refined","Refined"),("overlay","Overlay"),("alpha","Alpha"),("cutout","Áo tách nền")])
        self.build_page("product","Ảnh sản phẩm",[("product","Ảnh sản phẩm"),("mask","Mask sản phẩm"),("cutout","Sản phẩm tách nền"),("alpha","Alpha"),("overlay","Overlay"),("difference","So với Flood Fill")])
        self.status=tk.StringVar(value="Chọn ảnh để bắt đầu.")
        bottom=ttk.Frame(self,padding=(16,4));bottom.pack(fill="x")
        self.progress=ttk.Progressbar(bottom,mode="indeterminate",length=110)
        self.progress.pack(side="right")
        ttk.Label(bottom,textvariable=self.status,wraplength=950).pack(side="left",fill="x",expand=True)
        self.protocol("WM_DELETE_WINDOW",self.close)

    def button(self, parent, label, command, accent=False):
        b=ttk.Button(parent,text=label,command=command,style="Accent.TButton" if accent else "TButton")
        b.pack(side="left",padx=(0,6))
        self.controls.append((b,"normal"))
        return b

    def build_page(self, key, title, specs):
        page=ttk.Frame(self.tabs,padding=10); self.tabs.add(page,text=title)
        bar=ttk.Frame(page);bar.pack(fill="x",pady=(0,8))
        self.button(bar,"Chọn ảnh",lambda:self.choose(key))
        if key=="person":
            self.button(bar,"Mask đã lưu",self.choose_mask)
            self.button(bar,"Dùng YOLO",self.clear_mask)
            self.radius=ttk.Combobox(bar,values=list(RADII),state="readonly",width=18)
            self.radius.set("Tự động");self.radius.pack(side="left",padx=(0,8))
            self.radius.bind("<<ComboboxSelected>>", self.radius_changed)
            self.controls.append((self.radius,"readonly"))
        if key=="product":
            self.product_method=ttk.Combobox(bar,values=list(PRODUCT_METHODS),state="readonly",width=20)
            self.product_method.set("Tự động");self.product_method.pack(side="left",padx=(0,8))
            self.product_method.bind("<<ComboboxSelected>>",lambda e:self.invalidate("product"))
            self.controls.append((self.product_method,"readonly"))
            self.button(bar,"Weights áo",self.choose_product_weights)
            self.button(bar,"GT / bỏ GT",self.choose_product_gt)
        self.button(bar,"Phân tích",lambda:self.run(key),True)
        self.button(bar,"Lưu kết quả",lambda:self.save(key))
        info=ttk.Frame(page);info.pack(fill="x")
        if not hasattr(self,"info"):self.info={}
        self.info[key]=tk.StringVar(value="Chưa chọn ảnh.")
        ttk.Label(info,textvariable=self.info[key],wraplength=1100).pack(anchor="w")
        grid=ttk.Frame(page);grid.pack(fill="both",expand=True,pady=(8,0))
        self.panels[key]={}
        for i,(name,label) in enumerate(specs):
            p=ImagePanel(grid,label);p.grid(row=i//3,column=i%3,sticky="nsew",padx=4,pady=4)
            grid.rowconfigure(i//3,weight=1,uniform="row")
            grid.columnconfigure(i%3,weight=1,uniform="col")
            self.panels[key][name]=p

    def invalidate(self,key,keep_original=True):
        self.results.pop(key,None)
        for name,p in self.panels[key].items():
            if not (keep_original and name==key):
                p.show()

    def choose(self,key):
        if self.busy:return
        path=filedialog.askopenfilename(filetypes=FILE_TYPES)
        if not path:return
        try:
            arr,_=read_image(path,"RGB" if key=="person" else "RGBA")
        except Exception as e:
            messagebox.showerror("Không mở được ảnh",str(e),parent=self);return
        self.paths[key]=Path(path)
        if key=="person":self.mask_path=None
        else:self.product_gt=None
        self.invalidate(key,False)
        self.panels[key][key].show(arr)
        self.info[key].set(Path(path).name+(" | Chế độ YOLO" if key=="person" else ""))
        self.status.set("Đã nạp ảnh. Nhấn Phân tích.")

    def choose_product_weights(self):
        p=filedialog.askopenfilename(filetypes=[("PyTorch weights","*.pt")],parent=self)
        if p:self.product_weights=Path(p);self.invalidate("product");self.status.set("Đã chọn checkpoint áo riêng.")

    def choose_product_gt(self):
        if self.product_gt is not None:self.product_gt=None;self.invalidate("product");self.status.set("Đã bỏ GT.");return
        if not self.paths["product"]:return
        p=filedialog.askopenfilename(filetypes=[("Mask PNG","*.png")],parent=self)
        if p:self.product_gt=Path(p);self.invalidate("product");self.status.set("Đã chọn mask tham chiếu.")

    def radius_changed(self,event=None):
        self.invalidate("person")
        self.status.set("Radius đã thay đổi. Nhấn Phân tích để tính lại.")

    def choose_mask(self):
        if self.busy or not self.paths["person"]:return
        path=filedialog.askopenfilename(filetypes=FILE_TYPES,title="Chọn mask cùng ảnh người")
        if path:
            self.mask_path=Path(path);self.invalidate("person")
            self.info["person"].set(self.paths["person"].name+" | Mask: "+self.mask_path.name)

    def clear_mask(self):
        if self.busy:return
        self.mask_path=None;self.invalidate("person")
        self.info["person"].set((self.paths["person"].name if self.paths["person"] else "Chưa chọn ảnh")+" | Chế độ YOLO")

    def locked(self,value):
        self.busy=value
        for widget,state in self.controls: widget.configure(state="disabled" if value else state)
        if value:self.progress.start(12)
        else:self.progress.stop()

    def run(self,key):
        if self.busy:return
        path=self.paths[key]
        if not path:
            self.status.set("Hãy chọn ảnh trước.");return
        radius=RADII[self.radius.get()]
        mask=self.mask_path
        method=PRODUCT_METHODS[self.product_method.get()]
        weights,gt=self.product_weights,self.product_gt
        self.invalidate(key)
        self.locked(True)
        self.status.set("Đang xử lý...")
        def work():
            try:
                result=analyze_person(path,radius,mask) if key=="person" else analyze_product(path,method,weights,gt)
                self.jobs.put((key,result,None))
            except Exception as e:self.jobs.put((key,None,f"{type(e).__name__}: {e}"))
        threading.Thread(target=work,daemon=True).start()
        self.after(100,self.poll)

    def poll(self):
        try:key,result,error=self.jobs.get_nowait()
        except queue.Empty:
            self.after(100,self.poll);return
        self.locked(False)
        if error:
            self.status.set(error);messagebox.showerror("Xử lý ảnh",error,parent=self);return
        self.results[key]=result
        for name,p in self.panels[key].items():p.show(result.images[name])
        m=result.meta
        if key=="person":
            conf="—" if m["confidence"] is None else f"{m['confidence']:.3f}"
            line=f"{m['source']} | {m['device']} | Confidence: {conf} | {m['refinement_backend']} | Radius: {m['radius_used']} | {m['seconds']:.2f}s"
        else:
            line=f"{m['method']} | Diện tích mask: {100*m['area_fraction']:.1f}% | {m['seconds']:.2f}s. Kiểm tra viền bằng mắt."
            if m.get("reference_metrics"):
                q=m["reference_metrics"];line+=f" | IoU {q['iou']:.1%} | Dice {q['dice']:.1%} | BF1 {q['boundary_f1']:.1%}"
            if m.get("warnings"):line+=" | "+"; ".join(m["warnings"])
        self.info[key].set(Path(m["input"]).name+" | "+line)
        self.status.set("Hoàn tất. Có thể lưu ảnh và số liệu.")

    def save(self,key):
        if self.busy:return
        if key not in self.results:
            self.status.set("Chưa có kết quả mới để lưu.");return
        directory=filedialog.askdirectory(parent=self)
        if directory:
            try:self.status.set("Đã lưu: "+str(save_result(self.results[key],directory,key)))
            except Exception as e:messagebox.showerror("Lỗi lưu",str(e),parent=self)

    def close(self):
        if self.busy:
            if not messagebox.askyesno("Thoát","Đang xử lý. Bạn muốn dừng và thoát?",parent=self):return
        self.destroy()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--person",type=Path);p.add_argument("--mask",type=Path)
    p.add_argument("--product",type=Path);p.add_argument("--radius",type=int,default=0,choices=range(4))
    p.add_argument("--out",type=Path)
    p.add_argument("--product-method",choices=list(PRODUCT_METHODS.values()),default="auto")
    p.add_argument("--product-weights",type=Path);p.add_argument("--product-gt",type=Path)
    a=p.parse_args()
    if a.mask and not a.person:p.error("--mask cần --person")
    if a.person or a.product:
        for name,path in (("person",a.person),("product",a.product)):
            if path:
                res=analyze_person(path,a.radius,a.mask) if name=="person" else analyze_product(path,a.product_method,a.product_weights,a.product_gt)
                print(json.dumps(res.meta,ensure_ascii=False,indent=2))
                if a.out: print(save_result(res,a.out,name))
    else:App().mainloop()

if __name__=="__main__":main()
