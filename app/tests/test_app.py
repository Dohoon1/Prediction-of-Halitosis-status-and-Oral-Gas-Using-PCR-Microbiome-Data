"""개인 자료 없이 실행하는 기능 테스트. 입력은 모두 인공 경계값 또는 연습값임."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from openpyxl import load_workbook
from predict import (FIELDS, NUMERIC, TARGETS, EN, PE, CATS, MODEL_FILE, predict,
                     read_models, validate, features)
from sheet import read_one, write_template, save_result

TEST_ROW = dict(zip(FIELDS,[40,"F","No","Good",0,0]))
PARAMS = read_models()


def simulate(**changes):
    return predict({**TEST_ROW, **changes}, PARAMS)


class InferenceTests(unittest.TestCase):
    def test_golden_demo(self):
        out,notes=simulate()
        self.assertFalse(notes)
        self.assertEqual(out["class"],0)
        for k,v in zip(TARGETS,[0.46120502827248117,46.19341351998776,8.338128880913521,54.53154240090126]):
            self.assertAlmostEqual(out[k],v,places=8)

    def test_species_independence(self):
        base=simulate()[0]
        high=simulate(**{EN:1000000})[0]
        gas=simulate(**{PE:1000000})[0]
        self.assertEqual(high["class"],1)
        self.assertEqual(base["Halitosis"],gas["Halitosis"])
        for k in TARGETS[1:]:
            self.assertEqual(base[k],high[k])
            self.assertNotEqual(base[k],gas[k])

    def test_only_six(self):
        for k in FIELDS:
            row=TEST_ROW.copy()
            del row[k]
            with self.assertRaises(ValueError):
                validate(row)
        with self.assertRaises(ValueError):
            simulate(participant_id="X")

    def test_all_missing(self):
        for k in FIELDS:
            for v in (None," ",""):
                with self.assertRaises(ValueError):
                    simulate(**{k:v})

    def test_unseen_categories(self):
        for k in CATS:
            with self.assertRaises(ValueError):
                simulate(**{k:"Poor"})

    def test_valid_ranges(self):
        for k in NUMERIC:
            for v in ("-1","1,000",float('nan'),"Inf","abc","0xAB","1e-999","1e400","=1+2"):
                with self.assertRaises(ValueError):
                    simulate(**{k:v})
        for v in ("121","11.5"):
            with self.assertRaises(ValueError):
                simulate(Age=v)
        self.assertTrue(simulate(Age=1)[1])
        self.assertTrue(simulate(**{EN:"9e6"})[1])
        self.assertEqual(simulate(**{EN:"1e6"}),simulate(**{EN:1000000}))

    def test_encoder_and_order(self):
        row=validate({**TEST_ROW,"Sex":"M","Smoking":"Yes"})
        x=features(row,PARAMS["models"]["Halitosis"])
        self.assertEqual(x[2:],[0,1,0,1,1,0])
        self.assertEqual(predict(row,PARAMS),predict(dict(reversed(list(row.items()))),PARAMS))

    def test_negative_not_clipped(self):
        model=read_models()
        model["models"]["H2S_ppb"]["intercept"]=-10000.
        out,notes=predict(TEST_ROW,model)
        self.assertLess(out["H2S_ppb"],0)
        self.assertTrue(notes)

    def test_model_allowlist(self):
        content=json.loads(MODEL_FILE.read_text(encoding="utf-8"))
        self.assertEqual(set(content),{"version","threshold","categories","ranges","models"})
        self.assertEqual(set(content["ranges"]),set(NUMERIC))
        for m in content["models"].values():
            self.assertEqual(set(m),{"species","mean","scale","weights","intercept"})
        self.assertLess(MODEL_FILE.stat().st_size,5000)


class SheetTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        self.file=self.folder/"한 사람.xlsx"
        write_template(self.file)

    def fill(self,row=TEST_ROW,n=2):
        wb=load_workbook(self.file)
        for j,k in enumerate(FIELDS,1):
            wb["PCR"].cell(n,j,row[k])
        wb.save(self.file)
        wb.close()

    def test_workbook(self):
        with self.assertRaises(ValueError):
            read_one(self.file)
        self.fill()
        self.assertEqual(read_one(self.file),TEST_ROW)

    def test_formula(self):
        self.fill({**TEST_ROW,PE:"=1+2"})
        with self.assertRaises(ValueError):
            read_one(self.file)

    def test_multiple(self):
        self.fill()
        self.fill(n=3)
        with self.assertRaises(ValueError):
            read_one(self.file)

    def test_export(self):
        path=self.folder/"out.csv"
        save_result(path,*simulate())
        with path.open(encoding="utf-8-sig",newline="") as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),1)
        self.assertTrue(set(FIELDS).isdisjoint(rows[0]))
        self.assertEqual(float(rows[0]["uncalibrated_score"]),simulate()[0]["Halitosis"])


class DesktopTests(unittest.TestCase):
    def test_gui(self):
        from app import App, self_test, tk
        w=tk.Tk()
        w.withdraw()
        self_test(App(w))

    def test_actual_buttons(self):
        from app import App, tk
        w=tk.Tk()
        w.withdraw()
        self.addCleanup(w.destroy)
        a=App(w)
        w.update_idletasks()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"sample.xlsx"
            write_template(path)
            wb=load_workbook(path)
            for col,v in enumerate(TEST_ROW.values(),1):
                wb.active.cell(2,col,v)
            wb.save(path)
            wb.close()
            with patch("app.filedialog.askopenfilename",return_value=str(path)):
                a.load()
            a.predict_button.invoke()
            self.assertEqual(a.current,simulate())
            result=Path(tmp)/"test.csv"
            with patch("app.filedialog.asksaveasfilename",return_value=str(result)),patch("app.messagebox.showinfo"):
                a.savebutton.invoke()
            self.assertTrue(result.exists())
            a.inputs[EN].set("99")
            self.assertIsNone(a.current)
            self.assertEqual(a.score["text"],"—")
            self.assertEqual(a.savebutton["state"],"disabled")
            a.reset()
            self.assertTrue(all(not x.get() for x in a.inputs.values()))


if __name__=="__main__":
    unittest.main()
