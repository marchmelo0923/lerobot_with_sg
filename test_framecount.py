import os
import cv2 # OpenCV library

def get_frame_count(video_path):
    """
    Extracts the frame count from a video file.
    Returns the frame count if successful, otherwise None.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        return None
    
    # Get the frame count property
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return frame_count

def sum_video_frame_counts_in_folder(folder_path):
    """
    Calculates the total frame count of all MP4 videos in a specified folder.
    """
    total_frames = 0
    video_files_found = 0

    if not os.path.isdir(folder_path):
        print(f"Error: Folder not found: {folder_path}")
        return None

    print(f"Scanning folder: {folder_path}\n")

    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".mp4"):
            video_path = os.path.join(folder_path, filename)
            print(f"Processing video: {filename}...")
            
            frame_count = get_frame_count(video_path)
            
            if frame_count is not None:
                print(f"  Frames: {frame_count}")
                total_frames += frame_count
                video_files_found += 1
            else:
                print(f"  Could not retrieve frame count for {filename}.")
            print("-" * 30)
            
    if video_files_found == 0:
        print("No MP4 video files found in the specified folder.")
    else:
        print(f"\nProcessed {video_files_found} MP4 video file(s).")
        print(f"Total combined frame count: {total_frames}")
        
    return total_frames

# --- Main execution ---
if __name__ == "__main__":
    # IMPORTANT: Replace this with the actual path to your folder containing the videos
    target_folder = "/SSD/LSY/lerobot_dataset/pengripC/videos/chunk-000/observation.images.FrontCam" 
    
    # For example:
    # On Windows: target_folder = "C:\\Users\\YourUser\\Videos"
    # On macOS/Linux: target_folder = "/home/YourUser/Videos"
    
    if target_folder == "path/to/your/video_folder":
        print("Please update the 'target_folder' variable in the script with the path to your videos.")
    else:
        sum_video_frame_counts_in_folder(target_folder)