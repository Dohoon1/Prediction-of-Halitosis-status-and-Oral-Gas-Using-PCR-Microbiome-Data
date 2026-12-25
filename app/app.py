"""03. 연구용 데스크톱 UI. app.py → predict.py → models.json 순서로 동작함."""
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from predict import ROOT, EN, PE, CATS, FIELDS, TARGETS, VERSION, predict, read_models
from sheet import read_one, save_result, write_template

BG, CARD, NAVY = "#EEF3F6", "#FFFFFF", "#122D42"
TEAL, PALE, MUTED, LINE = "#006B60", "#E4F5F0", "#516879", "#D6E0E6"
RUST, SAND = "#933F15", "#FFF1DB"
FONT = "맑은 고딕"
CHOICES = {"Sex":{"여성  (F)":"F","남성  (M)":"M"},
           "Smoking":{"비흡연  (No)":"No","흡연  (Yes)":"Yes"},
           "Oral_hygiene":{"양호  (Good)":"Good","보통  (Moderate)":"Moderate"}}


def panel(parent,color=CARD,**kwargs):
    return tk.Frame(parent,bg=color,**kwargs)


def label(parent,text,size=14,ink=NAVY,bold=False,**kwargs):
    return tk.Label(parent,text=text,bg=parent["bg"],fg=ink,bd=0,padx=0,pady=0,
                    font=(FONT,-size,"bold" if bold else "normal"),anchor="w",**kwargs)


def button(parent,text,action,style="light"):
    base,ink,over={"light":("#E8EFF4",NAVY,"#D8E5ED"),
                   "solid":(TEAL,CARD,"#00584F"),
                   "dark":("#27455B",CARD,"#365C72")}[style]
    btn=tk.Button(parent,text=text,command=action,font=(FONT,-14,"bold"),
                  bg=base,fg=ink,activebackground=over,activeforeground=ink,
                  disabledforeground="#8293A0",relief="flat",borderwidth=0,
                  highlightthickness=0,padx=14,pady=9,cursor="hand2",takefocus=True)
    btn.bind("<Enter>",lambda e:btn.configure(bg=over) if btn["state"]!="disabled" else None)
    btn.bind("<Leave>",lambda e:btn.configure(bg=base))
    btn.bind("<FocusIn>",lambda e:btn.configure(bg=over))
    btn.bind("<FocusOut>",lambda e:btn.configure(bg=base))
    return btn


class App:
    def __init__(self,win):
        self.win=win
        win.title("PCR Predict   |   연구용 구취·가스 예측   ·   v"+VERSION)
        win.configure(bg=BG)
        if (ROOT/"app.ico").exists():
            win.iconbitmap(str(ROOT/"app.ico"))
        self.data=read_models()
        self.inputs={k:tk.StringVar(win) for k in FIELDS}
        self.widgets={}
        self.current=None
        width=min(1050,win.winfo_screenwidth()-50)
        height=min(772,win.winfo_screenheight()-96)
        win.geometry(f"{width}x{height}+{max(0,(win.winfo_screenwidth()-width)//2)}+{max(0,(win.winfo_screenheight()-height)//3)}")
        win.minsize(min(860,width),min(height,560))
        style=ttk.Style(win)
        style.theme_use("clam")
        style.configure("Field.TCombobox",padding=(9,8),foreground=NAVY,fieldbackground=CARD,
                        background="#F2F6F8",bordercolor=LINE,arrowcolor=TEAL,arrowsize=15)
        style.map("Field.TCombobox",fieldbackground=[("readonly",CARD)],
                  selectbackground=[("readonly",CARD)],selectforeground=[("readonly",NAVY)],
                  bordercolor=[("focus",TEAL)])
        win.option_add("*TCombobox*Listbox.font",(FONT,-14))
        self.canvas=tk.Canvas(win,bg=BG,highlightthickness=0,bd=0)
        self.bar=ttk.Scrollbar(win,orient="vertical",command=self.canvas.yview)
        self.hbar=ttk.Scrollbar(win,orient="horizontal",command=self.canvas.xview)
        win.grid_rowconfigure(0,weight=1)
        win.grid_columnconfigure(0,weight=1)
        self.canvas.grid(row=0,column=0,sticky="nsew")
        self.canvas.configure(yscrollcommand=self.bar.set,xscrollcommand=self.hbar.set)
        self.body=panel(self.canvas,BG)
        self.item=self.canvas.create_window(0,0,window=self.body,anchor="nw")
        self.body.bind("<Configure>",self.resize)
        self.canvas.bind("<Configure>",self.resize)
        win.bind("<MouseWheel>",self.scroll)
        win.bind("<Control-o>",lambda e:self.load())
        win.bind("<Control-Return>",lambda e:self.run())
        self.header()
        main=panel(self.body,BG)
        main.pack(fill="x",padx=24,pady=(20,14))
        main.grid_columnconfigure(0,weight=11,uniform="card")
        main.grid_columnconfigure(1,weight=10,uniform="card")
        left=panel(main,padx=23,pady=20)
        right=panel(main,padx=23,pady=20)
        left.grid(row=0,column=0,sticky="nsew",padx=(0,9))
        right.grid(row=0,column=1,sticky="nsew",padx=(9,0))
        self.form(left)
        self.results(right)
        footer=panel(self.body,BG)
        footer.pack(fill="x",padx=25,pady=(0,14))
        label(footer,"연구용 시제품   ·   외부 검증 전이며 진단이나 치료 결정에 사용할 수 없음.",13,MUTED,True).pack(side="left")
        label(footer,"오프라인 실행   /   입력값 자동 저장 안 함",13,TEAL,True).pack(side="right")
        for v in self.inputs.values():
            v.trace_add("write",self.changed)
        self.widgets["Age"].focus_set()

    def resize(self,event=None):
        w=max(900,self.canvas.winfo_width())
        self.canvas.itemconfigure(self.item,width=w)
        h=self.body.winfo_reqheight()
        self.canvas.configure(scrollregion=(0,0,w,h))
        if h>self.canvas.winfo_height():
            self.bar.grid(row=0,column=1,sticky="ns")
        else:
            self.bar.grid_remove()
        if w>self.canvas.winfo_width():
            self.hbar.grid(row=1,column=0,sticky="ew")
        else:
            self.hbar.grid_remove()

    def scroll(self,e):
        if self.bar.winfo_ismapped():
            self.canvas.yview_scroll(-int(e.delta/120),"units")

    def header(self):
        top=panel(self.body,NAVY,padx=25,pady=17)
        top.pack(fill="x")
        mark=tk.Canvas(top,width=48,height=48,bg=NAVY,bd=0,highlightthickness=0)
        mark.pack(side="left",padx=(0,13))
        pts=[(9,35),(23,10),(39,35)]
        mark.create_polygon(pts,outline="#5ADCC0",fill="",width=3)
        for i,(x,y) in enumerate(pts):
            mark.create_oval(x-6,y-6,x+6,y+6,outline=NAVY,fill=CARD if i==1 else "#5ADCC0")
        title=panel(top,NAVY)
        title.pack(side="left")
        label(title,"PCR Predict",24,CARD,True).pack(anchor="w")
        label(title,"구취 분류와 구강 가스 농도 예측   /   연구용  1.0",13,"#C1D9E4").pack(anchor="w")
        button(top,"모델 안내",self.about,"dark").pack(side="right")
        button(top,"Excel 양식 저장",self.template,"dark").pack(side="right",padx=9)

    def form(self,parent):
        row=panel(parent)
        row.pack(fill="x")
        label(row,"01    입력 정보",19,NAVY,True).pack(side="left")
        button(row,"Excel 불러오기",self.load).pack(side="right")
        label(parent,"한 사람의 임상정보와 PCR 원 측정값을 입력해 주세요.",13,MUTED).pack(anchor="w",pady=(8,15))
        grid=panel(parent)
        grid.pack(fill="x")
        for c in (0,1):
            grid.grid_columnconfigure(c,weight=1,uniform="input")
        for i,(key,name) in enumerate(zip(FIELDS[:4],["나이 (세)","성별","흡연 여부","구강위생"])):
            self.field(grid,i//2,i%2,key,name)
        panel(parent,LINE,height=1).pack(fill="x",pady=(5,15))
        row=panel(parent)
        row.pack(fill="x")
        label(row,"PCR 농도",15,TEAL,True).pack(side="left")
        label(row,"copies/mL",14,MUTED).pack(side="right")
        pcr=panel(parent)
        pcr.pack(fill="x",pady=(10,0))
        pcr.grid_columnconfigure(0,weight=1)
        self.field(pcr,0,0,EN,"E. nodatum   ·   구취 분류",True)
        self.field(pcr,1,0,PE,"P. endodontalis   ·   가스 회귀",True)
        self.feedback=label(parent,"측정값 0과 빈칸을 구분하고 로그 변환 없이 입력해 주세요.",13,MUTED,
                            wraplength=365,justify="left")
        self.feedback.pack(fill="x",pady=(0,13))
        actions=panel(parent)
        actions.pack(fill="x",side="bottom")
        button(actions,"초기화",self.reset).pack(side="left",padx=(0,10))
        self.predict_button=button(actions,"예측 실행   →",self.run,"solid")
        self.predict_button.pack(side="left",fill="x",expand=True)

    def field(self,grid,r,c,key,name,wide=False):
        box=panel(grid)
        box.grid(row=r,column=c,sticky="ew",pady=(0,14),padx=0 if wide else (0,7) if c==0 else (7,0))
        label(box,name,14,NAVY,True).pack(anchor="w",pady=(0,5))
        if key in CHOICES:
            w=ttk.Combobox(box,state="readonly",values=list(CHOICES[key]),textvariable=self.inputs[key],
                           style="Field.TCombobox",font=(FONT,-14),width=9)
            w.pack(fill="x")
            w.bind("<MouseWheel>",lambda e:"break")
        else:
            frame=panel(box,highlightbackground=LINE,highlightthickness=1)
            frame.pack(fill="x")
            w=tk.Entry(frame,textvariable=self.inputs[key],font=("Segoe UI",-17),bd=0,
                       fg=NAVY,insertbackground=TEAL,highlightthickness=0,width=9)
            w.pack(fill="x",padx=10,pady=8)
            w.bind("<FocusIn>",lambda e:frame.configure(highlightbackground=TEAL))
            w.bind("<FocusOut>",lambda e:frame.configure(highlightbackground=LINE))
        self.widgets[key]=w

    def results(self,parent):
        row=panel(parent)
        row.pack(fill="x")
        label(row,"02    예측 결과",19,NAVY,True).pack(side="left")
        self.state=label(row,"입력 대기",13,TEAL,True)
        self.state.pack(side="right",pady=6)
        out=panel(parent,PALE,padx=16,pady=13)
        out.pack(fill="x",pady=(16,12))
        label(out,"구취 분류 점수",14,TEAL,True).pack(anchor="w")
        row=panel(out,PALE)
        row.pack(fill="x",pady=(1,4))
        self.score=label(row,"—",30,NAVY,True)
        self.score.pack(side="left")
        self.code=label(row,"분류 코드   —",15,TEAL,True)
        self.code.pack(side="right")
        label(out,"기준 0.50 이상이면 1   ·   개인의 구취 확률이 아님",13,TEAL).pack(anchor="w")
        self.gas={}
        for key,name in zip(TARGETS[1:],["황화수소   H₂S","메틸메르캅탄   CH₃SH","총 휘발성 황화합물   VSCs"]):
            row=panel(parent)
            row.pack(fill="x",pady=10)
            label(row,name,14,NAVY,True).pack(side="left")
            label(row,"ppb",13,MUTED).pack(side="right",padx=(6,0))
            self.gas[key]=label(row,"—",19,NAVY,True)
            self.gas[key].pack(side="right")
            panel(parent,LINE,height=1).pack(fill="x")
        self.note=label(parent,"총 VSCs는 별도 모델로 예측하므로 두 가스의 합과 다를 수 있음.",
                        13,MUTED,wraplength=343,justify="left")
        self.note.pack(fill="x",pady=(14,15))
        self.savebutton=button(parent,"결과 저장  (.csv)",self.save)
        self.savebutton.pack(fill="x",side="bottom")
        self.savebutton.configure(state="disabled")

    def changed(self,*_):
        self.current=None
        self.state.configure(text="입력 대기",fg=TEAL)
        self.score.configure(text="—")
        self.code.configure(text="분류 코드   —")
        self.savebutton.configure(state="disabled")
        for w in self.gas.values():
            w.configure(text="—",fg=NAVY)
        self.note.configure(text="총 VSCs는 별도 모델로 예측하므로 두 가스의 합과 다를 수 있음.",fg=MUTED)
        self.feedback.configure(text="측정값 0과 빈칸을 구분하고 로그 변환 없이 입력해 주세요.",fg=MUTED)

    def reset(self):
        for var in self.inputs.values():
            var.set("")
        self.widgets["Age"].focus_set()
        self.canvas.yview_moveto(0)

    def apply(self,values):
        for k,v in values.items():
            if k in CATS:
                v=next(label for label,code in CHOICES[k].items() if code==v)
            self.inputs[k].set(str(int(v)) if k=="Age" else str(v))

    def run(self):
        self.changed()
        row={k:v.get() for k,v in self.inputs.items()}
        for k in CATS:
            row[k]=CHOICES[k].get(row[k],"")
        try:
            result,notes=predict(row,self.data)
        except (ValueError,ArithmeticError) as e:
            self.feedback.configure(text=str(e),fg=RUST)
            self.state.configure(text="입력 확인",fg=RUST)
            return
        self.current=(result,notes)
        self.state.configure(text="범위 확인" if notes else "예측 완료",fg=RUST if notes else TEAL)
        score=result["Halitosis"]
        rounded=f"{score:.4f}"
        if (float(rounded)>=0.5)!=bool(result["class"]):
            rounded="< 0.5000"
        self.score.configure(text=rounded)
        self.code.configure(text="분류 코드   "+str(result["class"]))
        for k,w in self.gas.items():
            v=result[k]
            w.configure(text=f"{v:,.2f}" if abs(v)<1e6 else f"{v:.3e}",fg=RUST if v<0 else NAVY)
        if notes:
            self.note.configure(text="\n".join(notes),fg=RUST)
        self.savebutton.configure(state="normal")

    def load(self):
        path=filedialog.askopenfilename(title="한 명용 PCR 입력 파일 선택",filetypes=[("Excel","*.xlsx")])
        if not path:
            return
        self.reset()
        try:
            self.apply(read_one(path))
        except ValueError as e:
            self.feedback.configure(text=str(e),fg=RUST)
        except Exception:
            self.feedback.configure(text="파일을 읽을 수 없음. 새 Excel 양식으로 다시 시도해 주세요.",fg=RUST)
        else:
            self.feedback.configure(text="한 명을 불러왔음. 항목과 단위를 확인한 후 예측을 실행해 주세요.",fg=TEAL)

    def template(self):
        self.write("PCR_Input.xlsx","Excel",write_template)

    def save(self):
        if self.current:
            self.write("PCR_Result.csv","CSV",lambda path:save_result(path,*self.current))

    def write(self,name,kind,writer):
        ext=Path(name).suffix
        path=filedialog.asksaveasfilename(title="안전한 로컬 폴더에 저장",initialfile=name,
                    defaultextension=ext,filetypes=[(kind,"*"+ext)])
        if not path:
            return
        if Path(path).suffix.lower()!=ext or Path(path).exists():
            messagebox.showwarning("저장 확인",f"기존 파일 보호를 위해 새로운 {ext} 파일 이름을 사용해 주세요.")
            return
        try:
            writer(path)
        except Exception:
            messagebox.showerror("저장 실패","저장 위치와 폴더 권한을 확인해 주세요.")
        else:
            messagebox.showinfo("저장 완료","새 파일을 저장했음.")

    def about(self):
        messagebox.showinfo("PCR Predict  1.0  |  연구용",
            "개발 자료 102명 (구취 30명, 비구취 72명)\n"
            "원고의 성별 기준과 다른 6명을 포함해 기존 라벨을 유지함.\n\n"
            "구취 분류  ·  E. nodatum + 임상 4항목, 로지스틱 회귀\n"
            "분류 코드 1은 구취군, 0은 비구취군 예측을 뜻함.\n"
            "점수는 확률 보정을 거치지 않았고 진단 근거가 아님.\n\n"
            "가스 3종  ·  P. endodontalis + 임상 4항목, Ridge 회귀\n"
            "총 VSCs는 학습 시 별도 결과변수로 사용함.\n\n"
            "개발 자료에서 관찰한 구강위생 범주는 양호와 보통뿐임.\n"
            "다른 범주를 임의로 대체하지 말 것. 외부 검증 전 연구용임.\n"
            "입력값은 자동 저장하지 않음. 저장한 결과는 민감 정보로 관리할 것.")


def self_test(ui):
    """패키징 후 실제 UI와 계산 경로에 공개된 경계값으로 기능 시험을 수행함."""
    ui.win.update_idletasks()
    ui.predict_button.invoke()
    if ui.current or ui.state["text"]!="입력 확인":
        raise RuntimeError("validation")
    ui.apply(dict(zip(FIELDS,[40,"F","No","Good",0,0])))
    ui.predict_button.invoke()
    if not ui.current or ui.savebutton["state"]!="normal":
        raise RuntimeError("prediction")
    ui.inputs[EN].set("1")
    if ui.current or ui.savebutton["state"]!="disabled":
        raise RuntimeError("stale")
    ui.reset()
    import tempfile
    from openpyxl import load_workbook
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"input.xlsx"
        write_template(path)
        book=load_workbook(path)
        for col,v in enumerate([40,"F","No","Good",0,0],1):
            book.active.cell(2,col,v)
        book.save(path)
        book.close()
        ui.apply(read_one(path))
        ui.run()
        save_result(Path(d)/"test.csv",*ui.current)
    ui.win.destroy()


if __name__=="__main__":
    root=tk.Tk()
    root.withdraw()
    testing=sys.argv[1:]==["--self-test"]
    try:
        app=App(root)
        if testing:
            self_test(app)
        else:
            root.deiconify()
            root.mainloop()
    except Exception:
        if testing:
            raise SystemExit(2)
        messagebox.showerror("PCR Predict","프로그램 시작 실패. 배포 파일과 모델 버전을 확인해 주세요.")
        raise SystemExit(1)
