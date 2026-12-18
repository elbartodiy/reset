"""Render the original 255-second Reset cue in stereo."""
import numpy as np
from scipy.signal import fftconvolve
from scipy.io.wavfile import write
import subprocess
R=32000
mix=np.zeros((255*R,2))
rng=np.random.default_rng(52)
def note(at,n,d,v,pad=False,pan=0):
    start=round(at*R)
    a=mix[start:start+round(d*R)]
    t=np.arange(len(a))/R
    phase=2*np.pi*440*2**((n-69)/12)*t
    if pad:
        y=sum(np.sin(phase*k*(1+det)+.14*np.sin(30*t))*w for det in [-.002,0,.002] for k,w in [(1,.33),(2,.1),(3,.06),(5,.026)])
        y*=np.sin(np.pi*t/d)**1.35
    else:
        y=sum(np.sin(phase*k*(1+.00008*k*k))*np.exp(-t*(1+.48*k))*w for k,w in enumerate([0,1,.55,.16,.23,.11,.05]))
        y*=np.minimum(t*210,1)*np.minimum((d-t)*9,1)
    a+=v*y[:,None]*np.sqrt([1-pan,1+pan])
def chord(at,ns,d,v):
    for j,n in enumerate(ns):note(at,n,d,v,True,(-.48,.47,0,.2)[j%4])
def theme(at,b,v,offset=0):
    for j,(k,n) in enumerate([(0,57),(.08,64),(.17,69),(1.5,71),(2,72),(3.5,64),(5,67),(6,62)]):
        note(at+k*b,n+offset,3,v*(.68 if j<2 else 1),pan=(-1)**j*.23)
for i,ns in enumerate([[38,57,64],[34,53,60],[36,55,62]]):chord(18+i*5,ns,8,.115)
for i,n in enumerate([38,38,34,33,31,33,38,37]):
    chord(33+i*6,[n,n+7,n+19],9,.14)
    for j in range(i+1):note(33+i*6+j*.7,n+12,.58,.067)
for i,n in enumerate([69,71,72,64,67]):note(84+i*1.32,n,4,.13)
chord(94,[34,53,57,64],12,.11)
chord(103,[33,52,58],12,.12)
theme(116,.76,.25)
for i,n in enumerate([38,41,36,31,34]):
    chord(123+6*i,[n,n+19,n+26],8,.115)
    for j in range(4):note(125+6*i+j*1.5,n+[12,19,26,19][j],3,.09)
theme(142,.72,.19)
for i in range(48):
    at=156+i*.55
    v=.05+.16*np.sin(i*np.pi/48)
    note(at,33 if i%4 else 26,.47,v)
    if i%2==0:note(at,[57,59,60,52,55,50][i//2%6],.38,v*.76)
    if i%4==0:chord(at,[33,40,58],3,v*.7)
chord(186,[38,45,64],8,.09)
for i,n in enumerate([69,71,72]):note(191+i*2,n,4,.13)
chord(195,[34,53,60],10,.125)
chord(201,[33,52,59],9,.16)
theme(215,1,.19)
for i,ns in enumerate([[38,53,57,64],[34,53,60,65],[41,57,60,67],[36,55,64,67],[31,50,58,65],[38,57,64,66]]):
    chord(217+i*5,ns,9,.145)
    chord(218+i*5,[ns[-1]+12,ns[1]+12],7,.07)
theme(230,.85,.19)
theme(239,1.07,.21)
for j,n in enumerate([50,57,62,66,69,76]):note(246+j*.11,n,5,.14)
for c in range(2):
    t=np.arange(3*R)/R
    ir=rng.normal(size=len(t))*np.exp(-3*t)*.006
    ir[:900]=0
    mix[:,c]+=fftconvolve(mix[:,c],ir)[:len(mix)]
mix[251*R:]=0
from scipy.signal import butter,sosfilt
def air(at,d,lo,hi,v):
    a=mix[int(R*at):int(R*(at+d))]
    t=np.arange(len(a))/R
    y=sosfilt(butter(2,[lo,hi],fs=R,btype='band',output='sos'),rng.normal(size=a.shape),axis=0)
    env=np.minimum(1,np.minimum(t,d-t)*10/d)*(.8+.2*np.sin(t*2.3))
    a+=y/y.std()*v*env[:,None]
for at,d in [(0,10),(18,15),(230,21)]:
    air(at,d,150,1500,.012)
    for k in (1,1.25,4.5,7):
        t=np.arange(6400)/R
        y=.018*np.sin(6.28*(2050*t+1600*t*t))*np.sin(np.pi*t/.2)**2
        i=int((at+k)*R)
        mix[i:i+len(t)]+=y[:,None]*[.65,1]
for at in (2,23,230,235):
    for j in range(5):air(at+j*.64,.24,100,2300,.023)
for at in (50,54,60,69,162,225):air(at,5,48,480,.035)
for at in (58,63,68):
    for n in (64,68):note(at,n,.8,.05)
air(33,15,90,280,.008)
air(79,37,80,350,.006)
for j in range(10):note(80+j*1.3,88,.14,.018)
for j in range(19):air(162+j*.55,.12,200,3500,.036)
write('/tmp/reset.wav',R,(np.tanh(mix*2)*30500).astype('int16'))
subprocess.run(['ffmpeg','-loglevel','error','-y','-i','/tmp/reset.wav','-b:a','160k','reset.mp3'],check=True)
