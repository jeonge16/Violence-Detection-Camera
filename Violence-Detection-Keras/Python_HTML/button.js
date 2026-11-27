// dom
const recordButton = document.querySelector(".test_btn1");
const stopButton = document.querySelector(".test_btn2");
const previewPlayer = document.querySelector("#preview");

// functions
function videoStart() {
  navigator.mediaDevices
    .getUserMedia({ video: true })
    .then((stream) => {
      previewPlayer.srcObject = stream;
    });
}
function stopRecording() {
  previewPlayer.srcObject.getTracks().forEach((track) => track.stop());
}

// event
recordButton.addEventListener("click", videoStart);
stopButton.addEventListener("click", stopRecording);
//playButton.addEventListener("click", playRecording);

