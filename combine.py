import os

# Directory containing the files
source_directory = "./"
output_file = "combined_output.txt"

# Define the size limit in bytes (20MB = 20 * 1024 * 1024 bytes)
SIZE_LIMIT = 1024 * 1024

def write_files_recursively(directory, outfile):
    for filename in os.listdir(directory):
        if "mlmodelc" in filename:
            continue
        file_path = os.path.join(directory, filename)
        if os.path.isfile(file_path):
            if os.path.getsize(file_path) > SIZE_LIMIT:
                outfile.write(f"Skipping file larger than 20MB: {file_path}\n")
                continue
            # Attempt to read the file and handle errors
            try:
                with open(file_path, "r", encoding="utf-8") as infile:
                    content = infile.read()
                    # Write the filename and its content to the output file
                    outfile.write(f"{file_path}:\n\n")
                    outfile.write(content + "\n")
                    outfile.write("\n---\n\n")
            except UnicodeDecodeError:
                outfile.write(f"Skipping binary or non-UTF-8 file: {file_path}\n")
        # If it's a directory, recurse into it
        elif os.path.isdir(file_path):
            write_files_recursively(file_path, outfile)

# Open the output file for writing
with open(output_file, "w", encoding="utf-8") as outfile:
    write_files_recursively(source_directory, outfile)

print(f"Combined content written to {output_file}")