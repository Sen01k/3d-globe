import argparse
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from controls import Controls
from tracking import (
    create_landmarker, ensure_model, open_camera, read_camera,
    track_hands, draw_skeletons, draw_pinches,
)

ROOT = Path(__file__).resolve().parent


class Earth:
    def __init__(self):
        self.texture=cv2.imread(str(ROOT/'assets/earth.jpg'))
        if self.texture is None:
            raise RuntimeError('Missing assets/earth.jpg. Restore the Earth texture.')
        # Fixed-resolution geometry keeps rendering cost independent of zoom.
        axis=np.linspace(-1,1,640,dtype=np.float32)
        self.x,self.y=np.meshgrid(axis,axis)
        r2=self.x*self.x+self.y*self.y
        self.mask=(r2<=1).astype(np.float32)
        z=np.sqrt(np.maximum(0,1-r2))
        self.normals=np.stack([self.x,-self.y,z],axis=-1)
        light=np.array([-0.6,0.35,0.72])
        light/=np.linalg.norm(light)
        self.shade=(.12+.88*np.clip(self.normals@light,0,1))[...,None]
        self.rim=((1-z)**3)[...,None]

    def render(self,background,yaw,pitch,center,diameter,zoom=1.0):
        height,width = background.shape[:2]
        cy,sy=np.cos(yaw),np.sin(yaw)
        cp,sp=np.cos(pitch),np.sin(pitch)
        rotation=np.array([[cy,sy*sp,sy*cp],[0,cp,-sp],[-sy,cy*sp,cy*cp]],dtype=np.float32)
        if zoom > 1.0:
            sx = self.x / zoom
            sy = self.y / zoom
            sz = np.sqrt(np.maximum(0.0, 1.0 - sx*sx - sy*sy))
            normals = np.stack([sx, -sy, sz], axis=-1)
        else:
            normals = self.normals
        n=normals@rotation
        th,tw=self.texture.shape[:2]
        u=((np.arctan2(n[:,:,0],n[:,:,2])/(2*np.pi)+.5)*(tw-1)).astype(np.float32)
        v=((.5-np.arcsin(np.clip(n[:,:,1],-1,1))/np.pi)*(th-1)).astype(np.float32)
        surface=cv2.remap(self.texture,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        surface=np.clip(surface*self.shade+self.rim*np.array([65,27,5]),0,255).astype(np.uint8)
        size=max(2,round(height*diameter))
        alpha=cv2.resize(self.mask,(size,size))[...,None]
        globe=cv2.resize(surface,(size,size))
        frame=background.copy()
        cx,cy=round(center[0]*width),round(center[1]*height)
        left,top=cx-size//2,cy-size//2
        x0,y0=max(0,left),max(0,top)
        x1,y1=min(width,left+size),min(height,top+size)
        if x1<=x0 or y1<=y0:
            return frame
        sl=np.s_[y0-top:y1-top,x0-left:x1-left]
        a=alpha[sl]
        frame[y0:y1,x0:x1]=(globe[sl]*a+frame[y0:y1,x0:x1]*(1-a)).astype(np.uint8)
        return frame


def draw_hands(frame, hands, pinching):
    draw_skeletons(frame, hands)
    draw_pinches(frame, hands, pinching)


def compose(renderer,control,background,hands=None):
    frame=(renderer.render(background,control.yaw,control.pitch,control.center,control.diameter,control.zoom)
           if control.visible else background.copy())
    # Tracking stays visible even where the globe overlaps a hand.
    if hands:
        draw_hands(frame,hands,control.pinching)
    return frame


def main():
    parser = argparse.ArgumentParser(description='Hand-controlled 3D Earth')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    camera = landmarker = None
    try:
        renderer = Earth()
        control = Controls()
        landmarker = create_landmarker(ensure_model())
        if args.self_test:
            background = np.full((720, 1280, 3), 110, np.uint8)
            assert not track_hands(landmarker, background, 1)
            assert np.array_equal(compose(renderer, control, background), background)
            control.visible = True
            assert not np.array_equal(compose(renderer, control, background), background)
            print('PASS: tracking and rendering initialized without a webcam.')
            return 0
        camera = open_camera(args.camera)
        cv2.namedWindow('Earth', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Earth', 1280, 720)
        print('Join both pinches, then pull apart to create Earth. Two pinches: move/resize.')
        print('Pinch + thumb up: spin any direction. Pinch + index up: zoom in/out.')
        print('R: reset. Q / Escape: quit. F: fullscreen. +/-: zoom.')
        stamp = 0
        fullscreen = False
        while True:
            preview = read_camera(camera, args.camera)
            height, width = preview.shape[:2]
            stamp = max(stamp + 1, int(time.perf_counter() * 1000))
            hands = track_hands(landmarker, preview, stamp)
            control.update(hands, width / height)
            cv2.imshow('Earth', compose(renderer, control, preview, hands))
            key = cv2.waitKey(1) & 255
            if key in (27, ord('q'), ord('Q')):
                break
            if key in (ord('r'), ord('R')):
                control.reset()
            if key in (ord('+'), ord('=')):
                control.zoom = min(6.0, control.zoom * 1.2)
            if key in (ord('-'), ord('_')):
                control.zoom = max(1.0, control.zoom / 1.2)
            if key in (ord('f'), ord('F')):
                fullscreen = not fullscreen
                cv2.setWindowProperty('Earth', cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            if cv2.getWindowProperty('Earth', cv2.WND_PROP_VISIBLE) < 1:
                break
        return 0
    except KeyboardInterrupt:
        return 0
    except (RuntimeError, OSError, ValueError, ImportError, cv2.error) as exc:
        print(f'Earth: {exc}', file=sys.stderr)
        return 1
    finally:
        if camera is not None:
            camera.release()
        if landmarker is not None:
            landmarker.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    raise SystemExit(main())
