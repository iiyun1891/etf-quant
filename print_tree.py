import os

def print_directory_tree(start_path, indent=''):
    for entry in os.listdir(start_path):
        path = os.path.join(start_path, entry)
        if os.path.isdir(path):
            print(f"{indent} {entry}/")
            print_directory_tree(path, indent + '    ')
        else:
            print(f"{indent} {entry}")

if __name__ == '__main__':
    root_path = os.path.dirname(os.path.abspath(__file__))  # 当前脚本目录
    print(f"项目根目录: {root_path}")
    print_directory_tree(root_path)