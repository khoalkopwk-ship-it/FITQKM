import unittest,tempfile
from pathlib import Path
import numpy as np
import cv2
from PIL import Image,ImageDraw
from product_seg import segment,iou
from product_dataset import metrics,run
from processing import analyze_product,save_result

class ProductTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(2)
        im=Image.new('L',(240,240));d=ImageDraw.Draw(im)
        d.polygon([(78,30),(96,24),(120,42),(144,24),(162,30),(210,86),(176,111),(160,96),(165,210),(75,210),(80,96),(64,111),(30,86)],fill=255)
        self.gt=np.array(im)>0
        self.rgba=np.full((240,240,4),255,np.uint8);self.rgba[self.gt,:3]=[24,70,120]
        self.rgba[65:75,106:134,:3]=255 # white print inside the silhouette
    def test_methods(self):
        for method in ('auto','flood','lab','grabcut'):
            images,meta=segment(self.rgba,method)
            self.assertGreater(iou(images['mask']>0,self.gt),.97,method)
            self.assertEqual(images['cutout'].shape,(240,240,4))
    def test_alpha_exact(self):
        self.rgba[:,:,3]=self.gt.astype(np.uint8)*255;self.rgba[30,78,3]=127
        for method in ('auto','flood','lab','grabcut'):
            images,meta=segment(self.rgba,method)
            self.assertTrue(np.array_equal(images['alpha'],self.rgba[:,:,3]))
    def test_gradient(self):
        rgba=self.rgba.copy(); y,x=np.indices(self.gt.shape); gray=200+((x+y)*.10).astype(np.uint8)
        rgba[~self.gt,:3]=gray[~self.gt,None]
        images,_=segment(rgba,'auto'); self.assertGreater(iou(images['mask']>0,self.gt),.97)
    def test_white_shirt_dark_print(self):
        rgba=self.rgba.copy();rgba[self.gt,:3]=[249,249,249];rgba[70:110,105:130,:3]=25
        images,_=segment(rgba,"auto");self.assertGreater(iou(images["mask"]>0,self.gt),.95)
    def test_white_print_preserved(self):
        images,_=segment(self.rgba,'auto'); self.assertTrue((images['mask'][65:75,106:134]==255).all())
    def test_empty(self):
        with self.assertRaises(ValueError):segment(np.full((100,100,4),255,np.uint8))
    def test_metrics(self):
        m=metrics(self.gt,self.gt); self.assertEqual(m,{'iou':1.,'dice':1.,'boundary_f1':1.})
    def test_dataset_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); inp=root/'in'; (inp/'shirt').mkdir(parents=True); (inp/'07_Bo_suit').mkdir()
            Image.fromarray(self.rgba).save(inp/'shirt'/'a.png');Image.fromarray(self.rgba).save(inp/'shirt'/'b.png')
            suit=self.rgba.copy();suit[0,0,:3]=0;Image.fromarray(suit).save(inp/'07_Bo_suit'/'s.png')
            gt=root/'gt'/'shirt';gt.mkdir(parents=True);Image.fromarray(self.gt.astype('uint8')*255).save(gt/'a.png')
            report=run(inp,root/'out',root/'gt',True);self.assertEqual(report['status'],{'excluded_set':1,'candidate':1,'duplicate':1})
            self.assertEqual(report['ground_truth_cases'],1);self.assertGreater(report['methods']['auto']['mean_iou'],.97)
            with self.assertRaises(ValueError):run(inp,root/'out')
            r=analyze_product(inp/'shirt'/'a.png');p=save_result(r,root/'saved','product');self.assertTrue((p/'alpha.png').is_file())
if __name__=='__main__':unittest.main()
