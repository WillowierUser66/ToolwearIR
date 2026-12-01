# Lepton FLIR 3.5 based IR Tool Wear Monitor 

## Quick Description 
As part of my doctoral dissertation [Citation pending] and subsequent research publication [Citation pending]. I built this app to monitor for tool wear of an endmill in real time during milling operations. The goal was to monitor the temperature of the endmill while cutting a sample part [Dissertation citation] and then develop a linear regression model to establish a relationship between tool wear and temperature. The intended end goal is to develop a low-cost tool wear sensor that can be integrated in any system, but that is in the future. I took heavy inspiration from Ramirez-Nunez *et al.* [[3]](https://link.springer.com/article/10.1007/s00170-018-2060-4) but of course, took my own approach.  
![T7-Flat_SS](https://github.com/user-attachments/assets/3a7ddc36-5355-466a-9625-391f0040f585)

## Camera Showcase 
The Lepton FLIR camera was chosen for this project since it is a low-cost, opensource IR camera with multiple modules ranging from arduino modules to USB modules. FLIR offers [dev kits](https://oem.flir.com/developer/lepton-family/) for LINUX, Windows and Raspberry Pi and code for the camera can be created using Python and MATLAB. FLIR even offers a [mobile SDK](https://oem.flir.com/developer/lepton-family/developer-mobile-sdk/) to develop IOs and Android mobile apps. [Third party modules](https://groupgets.com/collections/lepton) can also be used for other systems such as Arduino. In the case for the project the [PureThermal Mini Pro JST-SR](https://groupgets.com/products/purethermal-mini-pro-jst-sr) to connect the camera directly to a computer. The camera itself has a good enough resolution and temperature range for the application in question since the plas was to mount the camera directly on the spindle, please check the [camera description page](https://oem.flir.com/products/lepton/?model=500-0758-03&vertical=microcam&segment=oem) for more info.  
![lepton_pdp](https://github.com/user-attachments/assets/b41c1952-87d2-46bd-bae8-990dadeb8ad9)

## Code Description
The code produces an application using the [Tkinter](https://docs.python.org/3/library/tkinter.html) library which streams the IR image gathere from the Lepton FLIR 3.5 camera. A mask can be traced on top of the stream widget, this is intended to tell the edge detection algorithm where to detect the edges for the region of interest, the edge detection is done via the [OpenCV](https://opencv.org/) library. The average and maximum temperature are recorded over time once the "Start Recoding" button is press, the area of the ROI is also recorded since in literature it is mentioned that the temperature distribution along the endmill is an indicator of tool wear [[4]](https://www.mdpi.com/1424-8220/21/19/6687). A vertical line can also be traced, the purpose of the vertical line is to create 5 horizontal lines that act as ROIs and have the purpose of indicating the temperature distribution along the endmill. When the "Stop Recording" button is pressed then the app lets you save all the data into a CSV file. The lines are "upside down" because the camera was mounted that way in my project so the base of the endmill would be at the "top" of the image.  


## Installation Instructions
To intall the program is simple, just **clone** this git and follow the instructions from the **Jupyter** file inside the **Examples** directory but there are some recommendations that I have to make. First, the code is based on Python 3.13, so I would recommend sticking to this version. I have had problems with the **dlls** so I would strognly recommend creating a virtual environment for the application. Then is just a matter of installing the necessary libraries not described in the jupyter file such as Tkinter and OpenCV. If a virtual enviroment was created please make sure to install the libraries inside the environment. Usually Tkinter is already included in Python 3 by default but you can check in your terminal using:
```
python -m tkinter
```
To install OpenCV just run in your terminal:
```
pip install opencv-python
```
Or install all the libraries at once (inside the virtual environment):
```
pip install -r requirements.txt
```
Then start the app with `python IR_ToolWearapp.py`. If the camera is not connected yet, the app waits for it (red LED in the header) and connects as soon as it is plugged in.

### Raspberry Pi / Linux
The app also runs on Linux, including a Raspberry Pi 4 or 5 with the 64-bit Raspberry Pi OS. On Linux the FLIR Windows DLLs are not used: frames are read through the standard Linux video driver (V4L2) and camera commands (temperature range, model, serial number) go through the same driver, so no extra camera libraries are needed. Linux support is new and has so far been tested with simulated hardware only.

The Pi does not need a monitor. To set it up headless:
1. With **Raspberry Pi Imager**, write *Raspberry Pi OS (64-bit)* (the version with desktop) to the SD card. In the Imager settings set a hostname, user and password, enable **SSH**, and set up Wi-Fi if you are not using Ethernet.
2. Connect over SSH (`ssh <user>@<hostname>.local`) and enable remote desktop: `sudo raspi-config` → *Interface Options* → *VNC* → enable. Under *Display Options* set a VNC resolution such as 1600x900, since without a monitor the default is very small.
3. Install the app:
```
sudo apt install python3-tk python3-venv git v4l-utils
git clone https://github.com/WillowierUser66/ToolwearIR.git
cd ToolwearIR
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
4. Plug in the PureThermal and check that Linux sees it: `v4l2-ctl --list-devices` should list a *PureThermal* device. Your user must be in the `video` group (it is by default on Raspberry Pi OS; check with `groups`).
5. Connect with a VNC viewer from your laptop and run `python IR_ToolWearapp.py` from a terminal on the Pi's desktop.

To start the app automatically when the Pi's desktop starts, create `~/.config/autostart/toolwear.desktop` with:
```
[Desktop Entry]
Type=Application
Name=Tool Wear IR Monitor
Exec=/home/<user>/ToolwearIR/.venv/bin/python /home/<user>/ToolwearIR/IR_ToolWearapp.py
```
## References 
[1]  
[2]  
[3] J. A. Ramirez-Nunez, M. Trejo-Hernandez, R. J. Romero-Troncoso, G. Herrera-Ruiz, and R. A. Osornio-Rios, “Smart-sensor for tool-breakage detection in milling process under dry and wet conditions based on infrared thermography,” Int. J. Adv. Manuf. Technol., vol. 97, no. 5, Art. no. 5, July 2018, [doi: 10.1007/s00170-018-2060-4](https://link.springer.com/article/10.1007/s00170-018-2060-4).  
[4] N. Brili, M. Ficko, and S. Klančnik, “Tool Condition Monitoring of the Cutting Capability of a Turning Tool Based on Thermography,” Sensors, vol. 21, no. 19, Art. no. 19, Jan. 2021, [doi: 10.3390/s21196687](https://www.mdpi.com/1424-8220/21/19/6687).











