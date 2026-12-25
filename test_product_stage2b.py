import unittest,tempfile,csv,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from product_labeler import save_label,read_rows,group_map
from product_model import ProductUNet,letterbox,predict_product
from train_product import load_data,augment,loss_fn,LOSS_CHOICES
from processing import analyze_product
import torch

class Stage2BTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)/'raw';self.root.mkdir();self.labels=Path(self.tmp.name)/'labels';self.rows={}
        for i,s in enumerate(('train','val','test')):
            a=np.full((100,120,3),255,np.uint8);m=np.zeros((100,120),np.uint8);m[10+15*i:70+12*i,15+15*i:75+10*i]=255;
            if i==1:m[15:55,75:105]=255
            if i==2:m[10:90,10:30]=255
            a[m>0]=[20+i,45,70];Image.fromarray(a).save(self.root/f'{s}.png');save_label(self.root,self.labels,f'{s}.png',Image.fromarray(m),s,s,True,self.rows)
    def test_groups_and_hash(self):
        d=load_data(self.root,self.labels/'labels.csv');self.assertEqual([len(d[s]) for s in ('train','val','test')],[1,1,1]);p=self.root/'train.png';Image.new('RGB',(120,100)).save(p)
        with self.assertRaises(ValueError):load_data(self.root,self.labels/'labels.csv')
    def test_split_conflict(self):
        m=Image.open(self.labels/'products_gt'/'train.png')
        with self.assertRaises(ValueError):save_label(self.root,self.labels,'train.png',m,'test','train',True,self.rows)
    def test_draft_not_accepted(self):
        m=Image.open(self.labels/'products_gt'/'train.png');save_label(self.root,self.labels,'train.png',m,'train','train',False,self.rows)
        with self.assertRaises(ValueError):load_data(self.root,self.labels/'labels.csv',True)
    def test_pilot_requires_optin(self):
        p=self.labels/'labels.csv';s=p.read_text(encoding='utf-8-sig').replace('approved','pilot_polygon_review_required');p.write_text(s,encoding='utf-8-sig')
        with self.assertRaises(ValueError):load_data(self.root,p)
        self.assertEqual(len(load_data(self.root,p,True)['test']),1)
    def test_letterbox(self):
        x=np.zeros((120,60,3),np.uint8);m=np.ones((120,60),np.uint8);a,b,(ox,oy,w,h)=letterbox(x,m);self.assertEqual(a.shape,(192,192,3));self.assertEqual((w,h),(96,192));self.assertEqual(int(b.sum()),96*192)
    def test_model_roundtrip(self):
        torch.set_num_threads(2);p=self.labels/'model.pt';torch.save({'architecture':'FITQKM-ProductUNet-1','size':192,'state_dict':ProductUNet().state_dict(),'status':'pilot_not_approved'},p);a=np.zeros((90,130,3),np.uint8);mask,prob,meta=predict_product(a,p,'cpu');self.assertEqual(mask.shape,a.shape[:2]);self.assertEqual(prob.shape,a.shape[:2]);self.assertTrue(np.isfinite(prob).all());self.assertEqual(meta['model_status'],'pilot_not_approved')
    def test_missing_weights(self):
        with self.assertRaises(FileNotFoundError):analyze_product(self.root/'test.png','unet',self.labels/'missing.pt')
    def test_reference_metrics(self):
        r=analyze_product(self.root/'train.png','flood',gt_path=self.labels/'products_gt'/'train.png');self.assertGreater(r.meta['reference_metrics']['iou'],.98)
    def test_augmentation_invariants_and_seed(self):
        img=np.full((192,192,3),240,np.uint8);msk=np.zeros((192,192),np.uint8);msk[40:150,50:140]=1;img[msk>0]=[35,60,95]
        img_orig=img.copy();msk_orig=msk.copy()
        rng1=np.random.default_rng(42);rng2=np.random.default_rng(42)
        for _ in range(15):
            a1,m1=augment(img,msk,rng1,mode='v2')
            a2,m2=augment(img,msk,rng2,mode='v2')
            self.assertEqual(a1.shape,img.shape);self.assertEqual(m1.shape,msk.shape)
            self.assertTrue(np.array_equal(a1,a2));self.assertTrue(np.array_equal(m1,m2))
            self.assertTrue(np.isin(m1,[0,1]).all())
            self.assertGreater(m1.mean(),.005);self.assertLess(m1.mean(),.97)
        self.assertTrue(np.array_equal(img,img_orig));self.assertTrue(np.array_equal(msk,msk_orig))
    def test_multires_checkpoint_compatibility(self):
        torch.set_num_threads(2)
        for sz in (192,256,384):
            p=self.labels/f'model_{sz}.pt'
            torch.save({'architecture':'FITQKM-ProductUNet-1','size':sz,'state_dict':ProductUNet().state_dict(),'status':'trained_pending_test'},p)
            a=np.zeros((90,130,3),np.uint8);mask,prob,meta=predict_product(a,p,'cpu')
            self.assertEqual(mask.shape,a.shape[:2]);self.assertEqual(meta['input_size'],sz)
    def test_loss_functions_backward(self):
        logits=torch.randn(2,1,64,64,requires_grad=True);y=(torch.rand(2,1,64,64)>.5).float()
        for name in LOSS_CHOICES:
            logits.grad=None;l=loss_fn(logits,y,loss_name=name)
            self.assertTrue(torch.isfinite(l));l.backward();self.assertIsNotNone(logits.grad)
if __name__=='__main__':unittest.main()
