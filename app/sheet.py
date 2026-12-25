"""한 명용 입력 양식과 결과 파일. 학습용 Excel과 구분함."""
import csv
from pathlib import Path
from zipfile import ZipFile
from predict import FIELDS, CATS, validate, VERSION, TARGETS

HEAD = ("Age", "Sex", "Smoking", "Oral_hygiene",
        "E_nodatum_copies_mL", "P_endodontalis_copies_mL")


def write_template(path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    ws = wb.active
    ws.title = "PCR"
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "A2"
    ws.append(HEAD)
    ws.append([None]*6)
    for i, col in enumerate("ABCDEF"):
        ws.column_dimensions[col].width = (14,15,16,23,31,35)[i]
        for row in (1,2):
            cell=ws[col+str(row)]
            cell.fill=PatternFill("solid",fgColor="19334A" if row==1 else "DCF4EF")
            cell.font=Font(name="Calibri",bold=True,color="FFFFFF" if row==1 else "103A41", size=12)
            cell.alignment=Alignment(horizontal="center",vertical="center")
        if 0<i<=3:
            dv=DataValidation(type="list",formula1='"'+",".join(CATS[FIELDS[i]])+'"')
        else:
            dv=DataValidation(type="whole",operator="between",formula1="0",formula2="120") if i==0 else (
                DataValidation(type="decimal",operator="greaterThanOrEqual",formula1="0"))
        dv.showErrorMessage=True
        dv.error="입력 가능한 값과 단위를 안내 시트에서 확인해 주세요."
        ws.add_data_validation(dv)
        dv.add(col+"2")
    ws.row_dimensions[1].height=32
    ws.row_dimensions[2].height=36
    guide=wb.create_sheet("안내")
    guide.sheet_view.showGridLines=False
    guide.column_dimensions["A"].width=112
    for num, value in enumerate(["PCR Predict  1.0     /     한 사람 입력용 양식",
        "PCR 시트의 연두색 2행만 작성함. 이름, 환자 번호, 진단 결과, 수식, 추가 행은 입력하지 않음.",
        "Age는 만 나이(정수), Sex는 F(여성) 또는 M(남성), Smoking은 No(비흡연) 또는 Yes(흡연)로 입력함.",
        "Oral_hygiene은 연구 분류 기준의 Good(양호) 또는 Moderate(보통)만 지원함.",
        "마지막 두 열은 각각 E. nodatum과 P. endodontalis의 원 농도(copies/mL)임. 로그 변환하지 않음.",
        "결측을 0으로 대체하지 않음. 측정 결과가 0인 경우에만 0을 입력함.",
        "작성본은 민감한 정보이므로 안전한 로컬 폴더에 새 이름으로 저장함. 연구용으로만 사용함."],1):
        c=guide.cell(num,1,value)
        c.font=Font(name="Malgun Gothic",size=13 if num==1 else 11,bold=num==1,color="FFFFFF" if num==1 else "17364A")
        c.fill=PatternFill("solid",fgColor="13736D" if num==1 else "F1F7FA")
        c.alignment=Alignment(vertical="center",indent=1)
        guide.row_dimensions[num].height=34
    wb.save(path)
    wb.close()


def read_one(path):
    from openpyxl import load_workbook
    if Path(path).suffix.lower()!=".xlsx" or Path(path).stat().st_size>1_000_000:
        raise ValueError("한 명용 .xlsx 입력 양식만 지원함 (1 MB 이하)")
    with ZipFile(path) as z:
        if sum(f.file_size for f in z.infolist())>5_000_000 or len(z.infolist())>70:
            raise ValueError("파일이 입력 양식보다 큼. 새 양식에 한 명만 입력해야 함")
    wb=load_workbook(path,read_only=True,data_only=False,keep_links=False)
    try:
        if "PCR" not in wb.sheetnames:
            raise ValueError("PCR 시트가 없음. 제공된 입력 양식 사용이 필요함")
        ws=wb["PCR"]
        if (ws.max_column,ws.max_row)!=(6,2):
            raise ValueError("열 6개와 한 명의 입력 행만 허용함")
        head,values=tuple(ws.values)
        if head!=HEAD:
            raise ValueError("입력 양식의 열 이름 또는 순서가 다름")
        return validate(dict(zip(FIELDS,values)))
    finally:
        wb.close()


def save_result(path, result, warnings):
    """이름과 원 입력값을 출력하지 않음. 모델 결과도 민감하므로 사용자가 요청할 때만 저장함."""
    with open(path,"w",encoding="utf-8-sig",newline="") as out:
        writer=csv.writer(out)
        writer.writerow(["version","use","uncalibrated_score","threshold","model_class",
                         *TARGETS[1:],"notes"])
        writer.writerow([VERSION,"research only",result["Halitosis"],0.5,result["class"],
                         *(result[k] for k in TARGETS[1:])," ".join(warnings)])
