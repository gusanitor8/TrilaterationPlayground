from src.reader import read_file, read_data
from src.KalmanFilter import KalmanFilter
import numpy as np
import matplotlib.pyplot as plt


def run():
    filename = "data/casa_acc_test.txt"
    lines = read_file(filename=filename)
    data = read_data(lines=lines)  

    # attributes for the Kalman Filter
    P = np.array([
        [6,0,0,0],
        [0,6,0,0],
        [0,0,25,0],
        [0,0,0,25]
    ])

    F = np.array([
        [6,0,0,0],
        [0,6,0,0],
        [0,0,25,0],
        [0,0,0,25]
    ])

    H = np.array([
        [1,0,0,0],
        [0,1,0,0]
    ])

    # R = np.array([
    #     [ 4.35381267e-07,  3.87526507e-08,  1.55030147e-05, 1.33574068e-04],
    #     [ 3.87526507e-08,  4.38305849e-07, -2.12022546e-05, -3.67532336e-05],
    #     [ 1.55030147e-05, -2.12022546e-05,  2.01793188e+00, -5.69710043e-01],
    #     [ 1.33574068e-04, -3.67532336e-05, -5.69710043e-01, 3.23501772e+00]
    # ])
    R = np.diag([1.0, 1.0])

    w = np.array([0.05, 0.05, 0.1, 0.1])
    Q = np.diag(w**2) 


    # kalman filter instance
    filter = KalmanFilter(P=P, Q=Q, H=H, R=R)
    last_time = data[0][0]

    for datapoint in data:
        current_time = datapoint[0] 
        delta_time = current_time - last_time

        F = np.array([
            [1,0,delta_time,0],
            [0,1,0,delta_time],
            [0,0,1,0],
            [0,0,0,1]
        ])

        G = np.array([
            [0.5*delta_time, 0],
            [0, 0.5*delta_time],
            [delta_time, 0],
            [0, delta_time]
        ])

        filter.update_G(G=G)
        filter.update_F(F=F)        


        if datapoint[1] == "acc":
            if filter.get_x() is None:
                continue

            filter.update_u(u=datapoint[2][:2])
            filter.predict()            

        else:
            if filter.get_x() is None:
                x: np.ndarray = datapoint[2][:2]
                x = np.append(x, [0,0])
                filter.update_x(x=x)
                continue

            filter.update(z=datapoint[2][:2])

            if filter.u is not None:
                filter.predict()

            print(filter.get_x())

        last_time = current_time
        


if __name__ == "__main__":
    run()