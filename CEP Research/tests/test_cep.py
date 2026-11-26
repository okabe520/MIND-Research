
import sys
from collections import Counter
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from cep import configuration,rerank,signals
from evaluation import ranked,z

class CEPTests(unittest.TestCase):
    def test_feature_fields_and_latest_history(self):
        news={"A":("sports","",{"x","y"}),"B":("news","",{"z"}),"C":("sports","",{"y","z"})}
        row=(1,"user",0,["B"]+["A"]*50,[("C","1"),("B","0")])
        np.testing.assert_array_equal(signals(row,news,Counter(C=3),50),[[50,0],[1,0],[3,0]])

    def test_empty_history_uses_popularity(self):
        d={"offset":np.array([0,2,4]),"scores":np.zeros((2,4),np.float32),
           "y":np.array([1,0,0,1]),"ordinal":np.array([1,2,1,2]),
           "signals":np.array([[0,1,0,1],[0,1,0,1],[5,0,5,0]],np.float32),
           "history":np.array([0,1])}
        r,_=rerank(d,configuration())
        np.testing.assert_array_equal(r,[[1,2,1,2],[1,2,2,1]])

    def test_constant_signal_and_stable_ties(self):
        mask=np.array([[True,True,False]])
        np.testing.assert_array_equal(z(np.full((1,3),9,np.float32),mask),[[0,0,0]])
        np.testing.assert_array_equal(ranked([[0,0,0]],mask),[[1,2,3]])

if __name__=="__main__":
    unittest.main()
