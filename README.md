This is a repo for the code and 3d files for vslam lite on a cheapo farm robot. It's a monocular camera on raspberry pi 5. The camera is fixed pointing down and the robot runs in a grid pattern.

It does 3 things - distance calculation, turn 90/drive forward into new row, turn 90, then compare the current row (rotated 180) to the previous row to ensure the rows are parallel

Because of these simplifications it can run on really cheap hardware (<=$80). I think it could be optimized to run on a pi zero 2, saving even more money.

3d print the files, assemble according to the youtube video.  Put the vslam lite py file on your raspberry pi and install dependencies per the install instructions in the comments of the python file. Run it with:
python3 VSLAMlite_robot.py 300000 2
