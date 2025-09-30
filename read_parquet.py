import pandas as pd
import os
from pathlib import Path

def read_parquet_file(file_path):
    """
    Read a parquet file and return the data as a pandas DataFrame
    
    Args:
        file_path (str): Path to the parquet file
        
    Returns:
        pandas.DataFrame: The data from the parquet file
    """
    try:
        df = pd.read_parquet(file_path)
        return df
    except Exception as e:
        print(f"Error reading parquet file: {e}")
        return None

def get_frame_indices(file_path):
    """
    Read all frame indices from a parquet file
    
    Args:
        file_path (str): Path to the parquet file
        
    Returns:
        list: List of frame indices
    """
    df = read_parquet_file(file_path)
    if df is not None:
        return df['frame_index'].tolist()
    return []

def count_total_frames(directory_path):
    """
    Count total number of frames across all parquet files in a directory
    
    Args:
        directory_path (str): Path to the directory containing parquet files
        
    Returns:
        tuple: (total_frames, file_counts) where file_counts is a dict with file names and their frame counts
    """
    total_frames = 0
    file_counts = {}
    
    # Get all parquet files in the directory
    parquet_files = list(Path(directory_path).glob("*.parquet"))
    
    print(f"Found {len(parquet_files)} parquet files")
    
    for file_path in parquet_files:
        df = read_parquet_file(str(file_path))
        if df is not None:
            frame_count = len(df)
            file_counts[file_path.name] = frame_count
            total_frames += frame_count
            print(f"File: {file_path.name}, Frames: {frame_count}")
    
    return total_frames, file_counts

def main():
    # Directory containing parquet files
    data_dir = "/SSD/LSY/lerobot_dataset/pengripC/data/chunk-000"
    
    if os.path.exists(data_dir):
        total_frames, file_counts = count_total_frames(data_dir)
        print("\nSummary:")
        print(f"Total number of files: {len(file_counts)}")
        print(f"Total number of frames: {total_frames}")
    else:
        print(f"Directory not found: {data_dir}")

if __name__ == "__main__":
    main()
