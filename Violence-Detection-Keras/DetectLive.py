import cv2
import os
import sys
import numpy as np
import time
import datetime as dt
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import SGD
from DataGeneratorLive import DataGenerator
from ModulesLive import Video2Npy
from threading import Thread

DISPLAY_IMAGE_SIZE = 500
BORDER_SIZE = 50
FIGHT_BORDER_COLOR = (0, 0, 255)
NO_FIGHT_BORDER_COLOR = (0, 255, 0)    

sgd = SGD(lr=0.01, decay=1e-6, momentum=0.9, nesterov=True)
    
model = load_model('C:\\Users\\LG\\Downloads\\Violence-Detection-Keras\\Models\\keras_model.h5')

model.compile(optimizer=sgd,
              loss='categorical_crossentropy',
              metrics=['accuracy'])

class DetectViolence:
    def __init__(self,PATH_FILE_NAME_TO_SAVE_RESULT):
        # font for text used on video frames
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        
        self.capture = cv2.VideoCapture(0)
        W, H = 640, 480
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
        self.capture.set(cv2.CAP_PROP_FPS, 30)

        # Get some properties of VideoCapture (frame width, frame height and frames per second (fps)):
        self.frame_width = self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        self.frame_height = self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.listOfForwardTime = []
        self.FPS = 1/30
        self.FPS_MS = int(self.FPS * 1000)
        self.flag = False
        self.fc = 20.0
        self.codec = cv2.VideoWriter_fourcc('D', 'I', 'V', 'X')
        self.count = dt.datetime.now().hour-1
 
        # Print these values:
        print("CV_CAP_PROP_FRAME_WIDTH: '{}'".format(self.frame_width))
        print("CV_CAP_PROP_FRAME_HEIGHT : '{}'".format(self.frame_height))
        print("CAP_PROP_FPS : '{}'".format(self.fps))

        # Check if camera opened successfully
        if self.capture.isOpened() is False:
            print("Error opening the camera")

        self.flag = False
        # Read until video is completed

    def update(self):
        while True:
            self.ret, self.frame = self.capture.read()

            if self.count != dt.datetime.now().hour: # 시간이 바뀌면 영상파일을 새로 만든다. (시간으로 감지)
                self.count=dt.datetime.now().hour
                print('시간 변경 감지')
                
                print('파일 생성:',time.strftime('%Y-%m-%d %H:%M',time.localtime(time.time()))+'.avi')
                now = dt.datetime.now().strftime("%d_%H-%M-%S")
                video = cv2.VideoWriter("C:\\Users\\LG\\Downloads\\Violence-Detection-Keras\\Test\\Test1" + str(now) + ".avi", self.codec, 20.0, (self.frame.shape[1], self.frame.shape[0]))

            #frame = cv2.flip(frame,1) # 화면 반전 0: 상하, 1: 좌우
            # 시간 텍스트 출력
            cv2.putText(self.frame, text=time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(time.time())), org=(30, 450), fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=1, color=(0,255,0), thickness=2)
            if self.ret==True:
                #cv2.imshow("VideoFrame", self.frame)
                video.write(self.frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.flag = True
                    self.capture.release()
                    cv2.destroyAllWindows()
                    return None

    def CameraDetect(self):
        self.status, self.frame = self.capture.read()
        self.thread = Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()
        while self.capture.isOpened():
            cnt = 1
            frames = []

            while cnt < 64:
                self.status, self.frame = self.capture.read()
                frames.append(self.frame)
                
                if self.status is True:
                    startDetectTime = time.time()
                    endDetectTime = time.time()
                    self.listOfForwardTime.append(endDetectTime - startDetectTime)

                    if cnt >= 64:
                        break
                    else:
                        cnt += 1
            if self.flag:
                break
            else:
                dg = DataGenerator()

                vid = Video2Npy(frames)
                vid = dg.load_data(vid)
                preds = model.predict(np.expand_dims(vid, axis=0))
                preds = [round(preds[0][0]*100,3),round(preds[0][1]*100,3)]
                with open("C:\\Users\\LG\\Downloads\\Violence-Detection-Keras\\TF.txt",'w') as f:
                    if preds[0] >= 80:
                        f.truncate(0)
                        f.write('true')
                    else:
                        f.truncate(0)
                        f.write("false")
                f.close
                print(preds[0],preds[1])
        return None

main = DetectViolence("C:\\Users\\LG\\Downloads\\Violence-Detection-Keras\\Test\\Test1")

main.CameraDetect()
