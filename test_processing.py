"""Run from the project root: python -m unittest -v test_processing"""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from processing import (analyze_person, analyze_product, refine_scipy,
                        read_mask, read_image, save_result)

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        a=Image.new("RGB",(180,240),"#e7e7e7")
        m=Image.new("L",a.size,0)
        points=[(60,35),(75,30),(90,43),(105,30),(120,35),(145,78),(120,95),(113,85),(128,209),(52,209),(67,85),(60,95),(35,78)]
        ImageDraw.Draw(m).polygon(points,fill=255)
        a.paste("#235e85",mask=m)
        self.image=self.root/"person.png";a.save(self.image)
        self.mask=self.root/"mask.png";m.save(self.mask)
        self.product=self.root/"shirt.png";a.save(self.product)
        a.putalpha(m);self.transparent=self.root/"alpha.png";a.save(self.transparent)

    def test_four_radii_and_export(self):
        for radius in range(4):
            r=analyze_person(self.image,radius,self.mask,backend="scipy")
            self.assertEqual(r.meta["confidence"],None)
            self.assertEqual(r.images["cutout"].shape,(240,180,4))
            self.assertTrue(np.array_equal(r.images["cutout"][:,:,3],r.images["alpha"]))
            self.assertGreater(r.meta["iou_vs_raw"],.95)
            self.assertIn("không chạy YOLO",r.meta["source"])
            folder=save_result(r,self.root,"test")
            with Image.open(folder/"cutout.png") as im:self.assertEqual(im.mode,"RGBA")

    def test_png_alpha_preserved(self):
        r=analyze_product(self.transparent)
        self.assertTrue(np.array_equal(r.images["cutout"][:,:,3],np.array(Image.open(self.mask))))
        self.assertEqual(r.meta["method"],"PNG alpha")

    def test_solid_background(self):
        r=analyze_product(self.product)
        self.assertTrue(np.array_equal(r.images["mask"],np.array(Image.open(self.mask))))

    def test_wrong_size_rejected(self):
        p=self.root/"wrong.png";Image.new("L",(32,32),255).save(p)
        with self.assertRaises(ValueError):analyze_person(self.image,0,p)

    def test_empty_mask_rejected(self):
        p=self.root/"empty.png";Image.new("L",(180,240),0).save(p)
        with self.assertRaises(ValueError):analyze_person(self.image,0,p)

    def test_bad_product_rejected(self):
        p=self.root/"empty_product.png";Image.new("RGB",(180,240),"white").save(p)
        with self.assertRaises(ValueError):analyze_product(p)

    def test_resize(self):
        p=self.root/"large.png";Image.new("RGB",(1500,1200),"white").save(p)
        a,s=read_image(p);self.assertEqual(s,(1500,1200));self.assertEqual(a.shape,(800,1000,3))

    def test_invalid_radius(self):
        with self.assertRaises(ValueError):analyze_person(self.image,4,self.mask)

if __name__=="__main__":unittest.main()
