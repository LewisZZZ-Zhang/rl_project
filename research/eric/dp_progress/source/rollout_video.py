"""Stream images already rendered by the actual evaluation; no extra simsteps."""
from pathlib import Path
import subprocess,numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
class RolloutVideo:
 def __init__(self,path,goal):
  self.goal=goal;self.font=ImageFont.truetype(str(Path(__file__).with_name('video-font.ttf')),20)
  self.proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','768x456','-r','20','-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','20','-threads','1','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
 def write(self,ob,step,phase):
  c=Image.new('RGB',(768,456),'#15222a');d=ImageDraw.Draw(c)
  d.text((12,6),f'Actual final-policy evaluation | Goal: {self.goal:g} cm',font=self.font,fill='white')
  d.text((12,36),f'{phase.upper()} controls | {step/20:.2f}s    Front camera / Wrist camera',font=self.font,fill='white')
  pair=np.concatenate([ob['images'][k] for k in ['distance_front','robot0_eye_in_hand']],axis=1)
  c.paste(Image.fromarray(pair).resize((768,384)),(0,70));self.proc.stdin.write(np.asarray(c).tobytes())
 def close(self):
  self.proc.stdin.close();self.proc.wait()
