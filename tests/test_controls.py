import unittest
import numpy as np
from controls import Controls, index_up, thumb_up
from earth import Earth, compose

def hand(x,y=.5,pinch=True):
    p=np.zeros((21,3));p[:,:2]=[x,y]
    p[0,1]=y+.12;p[9,1]=y-.04
    p[4,:2]=[x-.01,y];p[8,:2]=[x+.01 if pinch else x+.15,y]
    return p

def fingers(x=.7):
    p=hand(x,pinch=False)
    p[2,:2]=[x-.04,.46]
    p[3,:2]=[x-.05,.38]
    p[4,:2]=[x-.06,.27]
    for tip,joint in [(8,6),(12,10),(16,14),(20,18)]:
        p[joint,:2]=[x,.43];p[tip,:2]=[x,.54]
    return p

def index_pose(x=.7, y=.5):
    p = hand(x, y=y, pinch=False)
    p[4, :2] = [x - .1, y]
    p[6, :2] = [x, y - .10]
    p[8, :2] = [x, y - .25]
    for tip, joint in [(12, 10), (16, 14), (20, 18)]:
        p[joint, :2] = [x, y - .07]
        p[tip, :2] = [x, y + .04]
    return p


def pair(distance):
    return {'Left':hand(.5-distance/2),'Right':hand(.5+distance/2)}

class Tests(unittest.TestCase):
    def summon(self):
        c=Controls();c.update(pair(.06),1,now=0);c.update(pair(.4),1,now=.1)
        self.assertTrue(c.visible)
        return c
    def test_requires_join_then_separate(self):
        c=Controls();c.update(pair(.4),1);self.assertFalse(c.visible)
        c.update(pair(.06),1);self.assertFalse(c.visible)
        c.update(pair(.4),1);self.assertTrue(c.visible)
    def test_release_cancels_summon(self):
        c=Controls();c.update(pair(.06),1);c.update({},1)
        c.update(pair(.4),1);self.assertFalse(c.visible)
    def test_resize_both_directions(self):
        c=self.summon();size=c.diameter;c.update(pair(.7),1)
        self.assertGreater(c.diameter,size)
        size=c.diameter;c.update(pair(.2),1);self.assertLess(c.diameter,size)

    def test_thumb_up_allows_relaxed_other_fingers(self):
        p=fingers();self.assertTrue(thumb_up(p,1))
        p[4]=[.64,.54,0];self.assertFalse(thumb_up(p,1))
        p=fingers();p[8,1]=.2;self.assertTrue(thumb_up(p,1))
        p=fingers();p[:,1]=1-p[:,1];self.assertFalse(thumb_up(p,1))

    def swipe(self,c=None,fps=30,duration=.4,pincher='Left',pointer='Right'):
        c=self.summon() if c is None else c
        start=c.last_time+.1
        for i in range(round(fps*duration)+1):
            x=.8-.3*i/(fps*duration)
            c.update({pincher:hand(.3),pointer:fingers(x)},1,now=start+i/fps)
        return c

    def test_either_hand_swipes_left_and_coasts(self):
        for pincher,pointer in [('Left','Right'),('Right','Left')]:
            c=self.swipe(pincher=pincher,pointer=pointer)
            self.assertLess(c.yaw,0);self.assertLess(c.spin_speed,0)
            self.assertEqual(c.pitch,.12)
            yaw,speed=c.yaw,abs(c.spin_speed)
            c.update({},1,now=c.last_time+.1)
            self.assertLess(c.yaw,yaw);self.assertLess(abs(c.spin_speed),speed)
            c.update({},1,now=c.last_time+60)
            self.assertEqual(c.spin_speed,0)

    def test_held_pose_spins_anywhere_in_frame(self):
        for x in [.15,.5,.85]:
            for yshift in [-.18,.25]:
                c=self.summon();p=fingers(x);p[:,1]+=yshift
                for i in range(31):
                    c.update({'Left':hand(.3),'Right':p},1,now=.2+i/30)
                self.assertLess(c.yaw,-1)
                self.assertAlmostEqual(c.spin_speed,-1.2)

    def test_brief_pose_dropout_is_bridged(self):
        c=self.summon();pose={'Left':hand(.3),'Right':fingers()}
        c.update(pose,1,now=.2);speed=c.spin_speed
        c.update({'Left':hand(.3)},1,now=.3)
        self.assertEqual(c.spin_speed,speed)
        c.update({'Left':hand(.3)},1,now=.5)
        self.assertLess(abs(c.spin_speed),abs(speed))

    def test_rotation_speed_is_proportional_to_swipe(self):
        slow=self.swipe(duration=.8);fast=self.swipe(duration=.4)
        self.assertAlmostEqual(fast.spin_speed,2*slow.spin_speed)

    def test_repeated_swipes_do_not_accumulate_speed(self):
        c=self.swipe();speed=c.spin_speed
        self.swipe(c=c)
        self.assertAlmostEqual(c.spin_speed,speed)
        self.swipe(c=c,duration=.8)
        self.assertAlmostEqual(c.spin_speed,speed/2)

    def test_speed_changes_within_one_swipe(self):
        c=self.summon()
        c.update({'Left':hand(.3),'Right':fingers(.8)},1,now=.2)
        c.update({'Left':hand(.3),'Right':fingers(.74)},1,now=.3)
        fast=c.spin_speed
        c.update({'Left':hand(.3),'Right':fingers(.71)},1,now=.4)
        self.assertAlmostEqual(c.spin_speed,fast/2)

    def test_old_gestures_and_pointer_alone_do_nothing(self):
        c=self.summon()
        for i in range(10):
            c.update({'Left':hand(.2+i*.03)},1,now=.2+i/30)
        c.update({'Right':fingers()},1,now=.6)
        self.assertEqual(c.yaw,0);self.assertEqual(c.pitch,.12)
        hidden=Controls()
        for i in range(10):
            hidden.update({'Left':hand(.3),'Right':fingers()},1,now=i/30)
        self.assertFalse(hidden.visible);self.assertEqual(hidden.yaw,0)

    def test_resize_overrides_spin_and_reset(self):
        c=self.swipe()
        yaw=c.yaw;size=c.diameter
        c.update(pair(.7),1,now=c.last_time+.1)
        self.assertEqual(c.yaw,yaw);self.assertGreater(c.diameter,size)
        self.assertFalse(c.spinning)
        c.reset();self.assertFalse(c.visible);self.assertEqual(c.yaw,0)

    def test_frame_rate_independence_and_reacquisition(self):
        a=self.swipe(fps=30);b=self.swipe(fps=60)
        self.assertAlmostEqual(a.spin_speed,b.spin_speed,delta=.02)
        speed=abs(a.spin_speed)
        a.update({},1,now=a.last_time+.1)
        a.update({'Left':hand(.3),'Right':fingers(.2)},1,now=a.last_time+.1)
        self.assertLess(abs(a.spin_speed),speed)
        held_speed=a.spin_speed
        a.update({'Left':hand(.3),'Right':fingers(.2)},1,now=a.last_time+.1)
        self.assertEqual(a.spin_speed,held_speed)

    def test_spin_right_and_vertical_tilt(self):
        c = self.summon()
        start = c.last_time + .1
        for i in range(13):
            p = fingers(.2 + .3 * i / 12)
            p[:, 1] -= .2 * i / 12
            c.update({'Left': hand(.3), 'Right': p}, 1, now=start + i / 30)
        self.assertGreater(c.yaw, 0)
        self.assertGreater(c.spin_speed, 0)
        self.assertLess(c.pitch, .12)
        self.assertLess(c.pitch_speed, 0)
        c.update({}, 1, now=c.last_time + 60)
        self.assertEqual(c.spin_speed, 0)
        self.assertEqual(c.pitch_speed, 0)

    def test_index_up_zoom_in_and_out_and_render(self):
        self.assertTrue(index_up(index_pose(), 1))
        self.assertFalse(index_up(fingers(), 1))
        c = self.summon()
        start = c.last_time + .1
        for i in range(6):
            c.update({'Left': hand(.3), 'Right': index_pose(.7, .6 - .03 * i)}, 1, now=start + i / 30)
        self.assertGreater(c.zoom, 1.0)
        zoomed = c.zoom
        for i in range(6):
            c.update({'Left': hand(.3), 'Right': index_pose(.7, .45 + .03 * i)}, 1, now=c.last_time + 1 / 30)
        self.assertLess(c.zoom, zoomed)
        self.assertGreaterEqual(c.zoom, 1.0)
        renderer = Earth()
        bg = np.zeros((360, 640, 3), dtype=np.uint8)
        normal = renderer.render(bg, 0.0, 0.12, np.array([.5, .5]), .4, zoom=1.0)
        zoomed_img = renderer.render(bg, 0.0, 0.12, np.array([.5, .5]), .4, zoom=2.5)
        self.assertFalse(np.array_equal(normal, zoomed_img))

    def test_only_sphere_changes_camera(self):
        renderer=Earth();c=Controls()
        bg=np.random.default_rng(1).integers(0,256,(360,640,3),dtype=np.uint8)
        np.testing.assert_array_equal(compose(renderer,c,bg),bg)
        c.visible=True;image=compose(renderer,c,bg)
        np.testing.assert_array_equal(image[:100],bg[:100])
        self.assertFalse(np.array_equal(image,bg))
        for center in [[0,0],[1,1],[-2,-2]]:
            c.center=np.array(center);self.assertEqual(compose(renderer,c,bg).shape,bg.shape)

if __name__=='__main__': unittest.main()
