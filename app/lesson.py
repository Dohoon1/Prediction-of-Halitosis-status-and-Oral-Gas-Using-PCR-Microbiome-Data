"""연습용 가상 입력만 사용함. 원자료를 읽지 않고 점수 계산을 한 단계씩 출력함."""
from predict import FIELDS, EN, PE, TARGETS, read_models, validate, features, sigmoid, predict

def main():
    data=read_models()
    # 기존 환자의 관측치가 아님. 여기서 기준값을 바꿔 작동 원리를 실습할 수 있음.
    row=validate(dict(zip(FIELDS,[40,"F","No","Good",0,0])))
    model=data["models"]["Halitosis"]
    print("1. 가상 연습 입력\n",row)
    x=features(row,model)
    print("\n2. 로지스틱 회귀의 입력 순서와 항목별 계산")
    names=["Age","E. nodatum","F","M","No","Yes","Good","Moderate"]
    z=model["intercept"]
    print(f"절편 = {z:.8f}")
    for name,value,coef in zip(names,x,model["weights"]):
        product=value*coef
        print(f"{name:12} {value:10.6f} × {coef:10.6f} = {product:10.6f}")
        z+=product
    print(f"\n3. 절편과 각 항의 합 = {z:.6f} → sigmoid = {sigmoid(z):.6f}")
    print("점수는 미보정 값이며 환자의 구취 발생 확률로 해석하지 않음.")
    print("\n4. 균종 하나만 변경한 가상 입력 비교")
    print("             분류 점수    코드     H2S     CH3SH    VSCs (ppb)")
    for title,changes in [("A",{}),("B",{EN:1000000}),("C",{PE:1000000})]:
        out,notes=predict({**row,**changes},data)
        print(f"{title:10}  {out['Halitosis']:10.4f}   {out['class']:4} "+
              " ".join(f"{out[k]:8.2f}" for k in TARGETS[1:]))
        if notes:
            print(" ".join(notes))
    print("A 기준 / B E. nodatum만 변경 / C P. endodontalis만 변경")

if __name__ == "__main__":
    main()
