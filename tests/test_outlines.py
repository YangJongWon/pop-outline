import base64
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import common
import serve
import watch
import import_coco
from common import extract

class GeometryTests(unittest.TestCase):
    def test_frame_clipping_is_reported_and_can_be_filtered(self):
        raw=np.full((1,2,32,32),-10,np.float32);raw[0,0,8:24,0:12]=10
        meta=dict(left=0,top=0,ax=1,ay=1,width=32,height=32)
        objects=extract(raw,meta,min_area=8,frame_margin_pixels=0)
        self.assertEqual(objects[0]['completeness']['edges'],['left'])
        self.assertFalse(objects[0]['completeness']['isCompleteInFrame'])
        self.assertEqual(extract(raw,meta,min_area=8,include_incomplete=False),[])
    def test_letterbox_contact_uses_image_edges_and_pixel_cell_bounds(self):
        raw=np.full((1,2,48,48),-10,np.float32);raw[0,0,12:26,34:48]=10
        meta=dict(left=0,top=12,ax=.1,ay=.1,width=480,height=240)
        objects=extract(raw,meta,min_area=8,frame_margin_pixels=0)
        self.assertEqual(objects[0]['completeness']['edges'],['top','right'])
    def test_concave_contour_is_not_replaced_with_a_box(self):
        raw=np.full((1,2,32,32),-10,np.float32);mask=np.zeros((32,32),np.uint8)
        cv2.fillPoly(mask,[np.array([[3,3],[12,3],[12,15],[26,15],[26,28],[3,28]])],1)
        raw[0,0][mask>0]=10
        objects=extract(raw,dict(left=0,top=0,ax=1,ay=1,width=32,height=32),min_area=8,epsilon=.5)
        self.assertEqual(len(objects),1);self.assertGreaterEqual(len(objects[0]['polygon']),6)
        self.assertLess(objects[0]['area'],(26-3)*(28-3))

class LabelTests(unittest.TestCase):
    def payload(self):
        out=io.BytesIO();Image.new('RGB',(100,100),'white').save(out,format='PNG')
        return {'image':base64.b64encode(out.getvalue()).decode(),'objects':[{'polygon':[[10,10],[70,10],[70,40],[40,40],[40,80],[10,80]]}]}
    def test_labels_store_whole_object_masks_and_no_text_fields(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(serve,'ROOT',Path(folder)),patch.object(serve,'rows',return_value=[]):
            result=serve.save_review(self.payload());records=list(Path(folder).glob('data/reviewed/*.jsonl'))
            self.assertEqual(result['objects'],1);self.assertEqual(len(records),1)
            masks=list(Path(folder).glob('data/reviewed/images/*-mask.png'));mask=cv2.imread(str(masks[0]),-1)
            self.assertEqual(mask[20,20],1);self.assertEqual(mask[70,70],0)
            self.assertNotIn('text',records[0].read_text());self.assertNotIn('amount',records[0].read_text())
    def test_price_only_payload_and_negative_conflicts_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(serve,'ROOT',Path(folder)),patch.object(serve,'rows',return_value=[]):
            payload=self.payload();payload['negative']=True
            with self.assertRaises(ValueError):serve.save_review(payload)
            payload=self.payload();payload.pop('objects');payload['lines']=[{'text':'198'}]
            with self.assertRaises(ValueError):serve.save_review(payload)

class WatchTests(unittest.TestCase):
    def test_failed_retraining_does_not_consume_new_outline_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'runs').mkdir();(root/'config.json').write_text('{"trigger":{"newReviewedImages":1}}')
            with patch.object(watch,'ROOT',root),patch.object(watch,'rows',return_value=[{'id':'poly1','contour_reviewed':True}]),patch.object(watch.subprocess,'run') as run:
                run.return_value.returncode=1;watch.check();self.assertFalse((root/'runs/watcher-state.json').exists());run.assert_called_once()

class ImportTests(unittest.TestCase):
    def test_numeric_region_class_is_rejected_before_reading_dataset(self):
        with self.assertRaises(ValueError):import_coco.import_coco('unused','unused','train',['price-tag-price'],'source','CC-BY-4.0')

if __name__=='__main__':unittest.main()
