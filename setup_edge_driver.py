#!/usr/bin/env python3
"""
Edge Driver Setup Script for Confluence PDF Downloader
This script helps set up the Edge WebDriver when automatic downloads fail due to network restrictions.
"""

import os
import platform
import shutil
import subprocess
import sys


def get_edge_version():
    """Get the installed Edge version."""
    try:
        if platform.system() == "Darwin":  # macOS
            result = subprocess.run(
                [
                    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
                    "--version",
                ],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                version = result.stdout.strip().split()[-1]
                return version
        elif platform.system() == "Windows":
            # Windows paths for Edge
            edge_paths = [
                r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            ]
            for path in edge_paths:
                if os.path.exists(path):
                    result = subprocess.run(
                        [path, "--version"], capture_output=True, text=True
                    )
                    if result.returncode == 0:
                        version = result.stdout.strip().split()[-1]
                        return version
        elif platform.system() == "Linux":
            result = subprocess.run(
                ["microsoft-edge", "--version"], capture_output=True, text=True
            )
            if result.returncode == 0:
                version = result.stdout.strip().split()[-1]
                return version
    except Exception as e:
        print(f"Error getting Edge version: {e}")
    return None


def check_existing_driver():
    """Check if Edge driver already exists in common locations."""
    driver_name = (
        "msedgedriver" if platform.system() != "Windows" else "msedgedriver.exe"
    )

    # Check PATH
    if shutil.which(driver_name):
        return shutil.which(driver_name)

    # Check common locations
    common_paths = [
        f"./{driver_name}",
        f"~/bin/{driver_name}",
        f"/usr/local/bin/{driver_name}",
        f"/usr/bin/{driver_name}",
    ]

    for path in common_paths:
        expanded_path = os.path.expanduser(path)
        if os.path.exists(expanded_path):
            return expanded_path

    return None


def create_download_instructions(edge_version):
    """Create instructions for manual driver download."""
    system = platform.system()

    if system == "Darwin":
        driver_url = (
            f"https://msedgedriver.azureedge.net/{edge_version}/edgedriver_mac64.zip"
        )
        filename = "edgedriver_mac64.zip"
        driver_name = "msedgedriver"
    elif system == "Windows":
        if platform.machine().endswith("64"):
            driver_url = f"https://msedgedriver.azureedge.net/{edge_version}/edgedriver_win64.zip"
            filename = "edgedriver_win64.zip"
        else:
            driver_url = f"https://msedgedriver.azureedge.net/{edge_version}/edgedriver_win32.zip"
            filename = "edgedriver_win32.zip"
        driver_name = "msedgedriver.exe"
    else:  # Linux
        driver_url = (
            f"https://msedgedriver.azureedge.net/{edge_version}/edgedriver_linux64.zip"
        )
        filename = "edgedriver_linux64.zip"
        driver_name = "msedgedriver"

    instructions = f"""
🔧 MANUAL EDGE DRIVER SETUP INSTRUCTIONS
========================================

Your Edge version: {edge_version}
Required driver URL: {driver_url}

OPTION 1: Download from a computer with internet access
------------------------------------------------------
1. On a computer with internet access, download: {driver_url}
2. Extract the {driver_name} file from {filename}
3. Copy {driver_name} to your current directory: {os.getcwd()}
4. Make it executable: chmod +x {driver_name}

OPTION 2: Use network proxy (if available)
------------------------------------------
1. Configure your proxy settings:
   export http_proxy=your_proxy_here
   export https_proxy=your_proxy_here
2. Try downloading:
   curl -L "{driver_url}" -o {filename}
3. Extract and setup the driver

OPTION 3: Alternative Edge setup
--------------------------------
You can also modify confluence_downloader.py to use Edge in a different mode
that might work better with your network restrictions.

After placing the driver file, run this script again to verify setup.
"""

    return instructions


def setup_driver_permissions(driver_path):
    """Set executable permissions for the driver."""
    try:
        os.chmod(driver_path, 0o755)
        print(f"✅ Set executable permissions for {driver_path}")
        return True
    except Exception as e:
        print(f"❌ Failed to set permissions: {e}")
        return False


def verify_driver_works(driver_path):
    """Test if the driver works correctly."""
    try:
        result = subprocess.run(
            [driver_path, "--version"], capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            print(f"✅ Edge driver is working correctly!")
            print(f"Driver version: {result.stdout.strip()}")
            return True
        else:
            print(f"❌ Driver test failed: {result.stderr}")
            return False
    except Exception as e:
        print(f"❌ Driver test failed: {e}")
        return False


def main():
    print("🚀 Edge Driver Setup for Confluence PDF Downloader")
    print("=" * 50)

    # Check Edge version
    edge_version = get_edge_version()
    if not edge_version:
        print("❌ Could not detect Edge browser installation.")
        print("Please install Microsoft Edge first.")
        return False

    print(f"✅ Found Edge version: {edge_version}")

    # Check existing driver
    existing_driver = check_existing_driver()
    if existing_driver:
        print(f"✅ Found existing driver: {existing_driver}")
        if verify_driver_works(existing_driver):
            print("🎉 Edge driver is already set up and working!")
            return True
        else:
            print("⚠️  Existing driver is not working properly.")

    # Check if driver exists in current directory
    driver_name = (
        "msedgedriver" if platform.system() != "Windows" else "msedgedriver.exe"
    )
    local_driver = os.path.join(os.getcwd(), driver_name)

    if os.path.exists(local_driver):
        print(f"✅ Found driver in current directory: {local_driver}")
        setup_driver_permissions(local_driver)
        if verify_driver_works(local_driver):
            print("🎉 Local Edge driver is working!")
            return True

    # Provide manual setup instructions
    print("📋 Manual setup required due to network restrictions:")
    print(create_download_instructions(edge_version))

    return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
