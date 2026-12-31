import subprocess,json,os,sys
subprocess.run([sys.executable,'-m','pip','install','-q','--break-system-packages','faster-whisper'],check=True)
import numpy as np
from faster_whisper import WhisperModel
os.makedirs('o',exist_ok=True)
raw=subprocess.run(['ffmpeg','-v','error','-t','300','-i','/tmp/src/all.wav','-f','f32le','-ac','1','-ar','16000','-'],capture_output=True).stdout
x=np.frombuffer(raw,np.float32)
m=WhisperModel('medium.en',compute_type='int8')
sg,_=m.transcribe(x,word_timestamps=True,vad_filter=False,condition_on_previous_text=False,initial_prompt='Assalamu alaikum, inshaAllah, halal, haram, riba, dropshipping, TikTok Shop, side hustle, alhamdulillah.')
W=[[round(w.start,2),round(w.end,2),w.word.strip()] for s in sg for w in s.words]
json.dump(W,open('o/words.json','w'),ensure_ascii=False)
h=160;rms=[round(float(np.sqrt((x[i:i+h]**2).mean())),4) for i in range(0,len(x)-h,h)]
json.dump(rms,open('o/rms.json','w'))
subprocess.run(['ffmpeg','-v','error','-i','/tmp/src/head.mov','-vf','fps=1/8,scale=300:-2,tile=6x6','-frames:v','1','-q:v','6','o/sheet.jpg'])
subprocess.run(['ffmpeg','-v','error','-ss','12','-i','/tmp/src/head.mov','-frames:v','1','-vf','scale=960:-2','-q:v','5','o/f.jpg'])
