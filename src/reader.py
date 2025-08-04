from typing import List
import re
import numpy as np


def read_file(filename: str) -> List[str]: 
    with open(filename, 'r') as file:
        lines = file.readlines()
        return lines
    
def read_data(lines: List[str]):
    data = []
    
    for line in lines:
        if len(line) < 9:
            continue

        elif line[:9].lower() == "timestamp":
            tuple = process_line(type="pos", line=line)
            data.append(tuple)

        elif line[:4].lower() == "time":
            tuple = process_line(type="acc", line=line)
            data.append(tuple)

    data = sort_by_time(data=data)
    return data

def sort_by_time(data: List) -> List:
    sorted_data = sorted(data, key=lambda tup: tup[0])
    return sorted_data

def process_line(type: str, line: str):
    if type == "acc":        
        # retrive timestamp
        time = line[5:]
        time = time.lstrip()
        time = time.split(" ")[0]
        time = time[:-1]
        time = float(time)

        # coordinates        
        float_pattern = r'-?\d+(?:\.\d+)?(?:e[+-]?\d+)?'
        regex = rf'x:({float_pattern}), y:({float_pattern}), z:({float_pattern})'
        match = re.search(regex, line)
        x, y, z = map(float, match.groups())
        
        return (time, "acc", np.array((x, y, z)))
    
    elif type == "pos":    
        # retrive timestamp
        time = line[10:]
        time = time.lstrip()
        time = time.split(" ")[0]
        time = time[:-1]
        time = float(time)        

        # coordinates
        match = re.search(r'Coordinate\(x:\s*(-?\d+\.\d+),\s*y:\s*(-?\d+\.\d+),\s*z:\s*(-?\d+\.\d+)\)', line)
        x, y, z = map(float, match.groups())

        return (time, "pos", np.array((x, y, z)))