import unittest
from engine import *
class Test(unittest.TestCase):
    def test_sleeves(self):
        person=Image.new('RGB',(331,549),(190,140,120))
        shirt=Image.new('RGB',(331,549),(60,130,150))
        p=np.array([[119,154],[157,180],[193,154],[251,185],[276,435],[244,435],[234,279],[243,461],[68,461],[79,279],[67,435],[35,435],[58,185],[51,444],[260,444],[155,149]])
        short=p.copy()
        short[[4,5,10,11]]=[[286,278],[235,288],[76,288],[28,278]]
        protect=np.zeros((549,331),bool)
        protect[280:300,150:165]=True
        for old in (p,short):
            for new in (p,short):
                out,m,_=compose(person,shirt,old,short[:13],new[:13],protect=protect)
                self.assertTrue((np.asarray(out)[protect]==np.asarray(person)[protect]).all())
                self.assertTrue(np.array_equal(m['gap'],m['skin']|m['rest']))
                self.assertFalse((m['gap']&m['new']).any())
                self.assertEqual(out.getpixel((100,320)),(60,130,150))
                if old is p and new is short: self.assertGreater(m['skin'].sum(),5000)
    def test_fold(self):
        with self.assertRaises(ValueError):
            warp(np.zeros((4,4,3)),np.ones((4,4)),np.zeros((13,2)),np.zeros((13,2)),(4,4))
