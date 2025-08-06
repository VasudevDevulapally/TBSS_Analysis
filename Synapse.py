import os
import sys
from pathlib import Path

def install_synapseclient():
    """
    Install synapseclient if not available
    """
    try:
        import subprocess
        print("Installing synapseclient...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "synapseclient"])
        print("synapseclient installed successfully!")
        return True
    except Exception as e:
        print(f"Failed to install synapseclient: {e}")
        print("Please install manually with: pip install synapseclient")
        return False

def check_and_import_synapse():
    """
    Check if synapseclient is available and import it
    """
    try:
        import synapseclient
        import synapseutils
        return synapseclient, synapseutils
    except ImportError:
        print("synapseclient not found. Attempting to install...")
        if install_synapseclient():
            try:
                import synapseclient
                import synapseutils
                return synapseclient, synapseutils
            except ImportError:
                print("Installation failed. Please install manually:")
                print("pip install synapseclient")
                return None, None
        else:
            return None, None

def login_with_token():
    """
    Quick login with just a token for immediate use
    """
    synapseclient, synapseutils = check_and_import_synapse()
    if not synapseclient:
        return None
    
    print("\nQuick LATAM_DATABASE Token Login")
    print("=" * 40)
    print("IMPORTANT: You need the actual token VALUE, not the token name!")
    print("The token should look like: eyJ0eXAiOiJKV1QiLCJhbGciOiJSUzI1NiIs...")
    print("=" * 40)
    print("\nTo get your token value:")
    print("1. Go to https://www.synapse.org/")
    print("2. Click on your profile > Account Settings")
    print("3. Go to 'Personal Access Tokens' tab")
    print("4. Find your 'LATAM_DATABASE' token")
    print("5. Click 'Show Token' or the eye icon")
    print("6. Copy the ENTIRE token string (starts with 'eyJ' usually)")
    print("\nEnter your LATAM_DATABASE Personal Access Token VALUE:")
    token = input("Token (paste the long string): ").strip()
    
    if not token:
        print("No token provided.")
        return None
    
    # Validate token format
    if len(token) < 50:
        print("Warning: This token seems too short. Make sure you copied the entire token value.")
        print("Token names like 'LATAM_DATABASE' won't work - you need the actual token string.")
        return None
    
    if token in ['LATAM_DATABASE', 'LATAM', 'latam_database']:
        print("ERROR: You entered the token NAME, not the token VALUE!")
        print("You need to get the actual token string from Synapse web interface.")
        print("The token should be a long string starting with something like 'eyJ'")
        return None
    
    try:
        syn = synapseclient.Synapse()
        syn.login(authToken=token)
        print("Successfully logged in with token!")
        return syn
    except Exception as e:
        print(f"Token login failed: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure you copied the ENTIRE token value")
        print("2. Check that the token hasn't expired")
        print("3. Verify you have access to syn53972968")
        print("4. Try generating a new token")
        return None

def create_synapse_config():
    """
    Create a .synapseConfig file for authentication with improved format
    """
    config_path = Path.home() / ".synapseConfig"
    
    print("\nCreating Synapse configuration for LATAM_DATABASE...")
    print("Please enter your Synapse credentials:")
    
    username = input("Username/Email: ").strip()
    
    # Option 1: Use API key (recommended)
    print("\nChoose authentication method:")
    print("1. LATAM_DATABASE Personal Access Token (recommended)")
    print("2. Password")
    choice = input("Enter choice (1 or 2): ").strip()
    
    if choice == "1":
        print("\n" + "=" * 50)
        print("GETTING YOUR TOKEN VALUE:")
        print("1. Go to https://www.synapse.org/")
        print("2. Click your profile > Account Settings")
        print("3. Go to 'Personal Access Tokens' tab")
        print("4. Find your 'LATAM_DATABASE' token")
        print("5. Click 'Show Token' or the eye icon")
        print("6. Copy the ENTIRE long token string")
        print("=" * 50)
        
        api_key = input("LATAM_DATABASE Personal Access Token VALUE (long string): ").strip()
        
        # Validate token
        if len(api_key) < 50:
            print("Warning: This token seems too short. Please verify you copied the entire token.")
        
        if api_key in ['LATAM_DATABASE', 'LATAM', 'latam_database']:
            print("ERROR: You entered the token NAME, not the VALUE!")
            print("Please get the actual token string from Synapse.")
            return False
        
        # Create proper config format
        config_content = f"""[authentication]
username = {username}
apikey = {api_key}
"""
    else:
        import getpass
        password = getpass.getpass("Password: ")
        config_content = f"""[authentication]
username = {username}
password = {password}
"""
    
    try:
        # Remove existing config file if it exists
        if config_path.exists():
            config_path.unlink()
            
        with open(config_path, 'w') as f:
            f.write(config_content)
        
        # Set proper permissions (readable only by owner)
        config_path.chmod(0o600)
        
        print(f"LATAM_DATABASE configuration saved to: {config_path}")
        
        # Test the configuration immediately
        print("Testing configuration...")
        try:
            synapseclient, _ = check_and_import_synapse()
            test_syn = synapseclient.Synapse()
            test_syn.login()
            print("Configuration test successful!")
            return True
        except Exception as e:
            print(f"Configuration test failed: {e}")
            print("The config file was created but authentication failed.")
            print("Please verify your credentials.")
            return False
            
    except Exception as e:
        print(f"Failed to create config file: {e}")
        return False

def test_direct_login():
    """
    Test login with direct token without saving to config
    """
    print("\nDirect Token Test (no config file)")
    print("Enter the token you just used:")
    token = input("Token: ").strip()
    
    if not token:
        return False
        
    try:
        synapseclient, _ = check_and_import_synapse()
        syn = synapseclient.Synapse()
        syn.login(authToken=token)
        print("Direct token login successful!")
        
        # Test access to the specific folder
        try:
            entity = syn.get('syn53972968', downloadFile=False)
            print(f"Access confirmed to: {entity.name}")
            return syn
        except Exception as e:
            print(f"Token works but no access to syn53972968: {e}")
            return None
            
    except Exception as e:
        print(f"Direct token login failed: {e}")
        return None

def create_synapse_config_old():
    """
    Create a .synapseConfig file for authentication
    """
    config_path = Path.home() / ".synapseConfig"
    
    print("\nCreating Synapse configuration for LATAM_DATA...")
    print("Please enter your Synapse credentials:")
    
    username = input("Username/Email: ").strip()
    
    # Option 1: Use API key (recommended)
    print("\nChoose authentication method:")
    print("1. LATAM_DATA Personal Access Token (recommended)")
    print("2. Password")
    choice = input("Enter choice (1 or 2): ").strip()
    
    if choice == "1":
        print("\n" + "=" * 50)
        print("GETTING YOUR TOKEN VALUE:")
        print("1. Go to https://www.synapse.org/")
        print("2. Click your profile > Account Settings")
        print("3. Go to 'Personal Access Tokens' tab")
        print("4. Find your 'LATAM_DATA' token")
        print("5. Click 'Show Token' or the eye icon")
        print("6. Copy the ENTIRE long token string")
        print("=" * 50)
        
        api_key = input("LATAM_DATA Personal Access Token VALUE (long string): ").strip()
        
        # Validate token
        if len(api_key) < 50:
            print("Warning: This token seems too short. Please verify you copied the entire token.")
        
        if api_key in ['LATAM_DATA', 'LATAM', 'LATAM_DATA']:
            print("ERROR: You entered the token NAME, not the VALUE!")
            print("Please get the actual token string from Synapse.")
            return False
            
        config_content = f"""[authentication]
username = {username}
apikey = {api_key}

# LATAM_DATA configuration
# Token name: LATAM_DATA
# Synapse folder ID: syn53972968
"""
    else:
        import getpass
        password = getpass.getpass("Password: ")
        config_content = f"""[authentication]
username = {username}
password = {password}

# LATAM_DATA configuration
# Token name: LATAM_DATA
# Synapse folder ID: syn53972968
"""
    
    try:
        with open(config_path, 'w') as f:
            f.write(config_content)
        print(f"LATAM_DATA configuration saved to: {config_path}")
        return True
    except Exception as e:
        print(f"Failed to create config file: {e}")
        return False

def show_token_help():
    """
    Show detailed instructions for getting the token value
    """
    print("\n" + "=" * 60)
    print("HOW TO GET YOUR SYNAPSE TOKEN VALUE")
    print("=" * 60)
    print("\nYou have token NAMES but need token VALUES:")
    print("- LATAM_DATA (this is just the name)")
    print("- LATAM (this is just the name)")
    print("\nTo get the actual token VALUE:")
    print("\n1. Go to https://www.synapse.org/ in your browser")
    print("2. Log in with your account")
    print("3. Click on your profile picture/name (top right)")
    print("4. Select 'Account Settings'")
    print("5. Click on 'Personal Access Tokens' tab")
    print("6. You'll see your tokens:")
    print("   - LATAM_DATA (Permissions: ViewDownloadModify)")
    print("   - LATAM (Permissions: ViewDownloadModify)")
    print("\n7. Click 'Show Token' or the eye icon next to 'LATAM_DATA'")
    print("8. Copy the ENTIRE token string that appears")
    print("   - It should be very long (100+ characters)")
    print("   - It usually starts with 'eyJ' or similar")
    print("   - Example: eyJ0eXAiOiJKV1QiLCJhbGciOiJSUzI1NiIs...")
    print("\n9. Paste that long string when prompted for token")
    print("\nCommon mistakes:")
    print("- Don't use the token NAME ('LATAM_DATA')")
    print("- Don't use partial token")
    print("- Make sure you copy the complete string")
    print("=" * 60)

def download_LATAM_DATA():
    """
    Download LATAM_DATA MRI data from Synapse repository
    Following the specific instructions for syn53972968
    """
    # Check and import synapseclient
    synapseclient, synapseutils = check_and_import_synapse()
    if not synapseclient:
        return None
    
    try:
        # Initialize Synapse client
        syn = synapseclient.Synapse()
        
        # Authentication methods (try in order):
        login_successful = False
        
        print("Connecting to Synapse for LATAM_DATA...")
        
        # Method 1: Try existing config file
        try:
            syn.login()  # This will use .synapseConfig if it exists
            print("Logged in using existing LATAM_DATA credentials")
            login_successful = True
        except Exception as e:
            print(f"Config file login failed: {e}")
            
            # Method 2: Try quick token login
            print("\nTrying direct token authentication...")
            syn = login_with_token()
            if syn:
                login_successful = True
            else:
                # Method 3: Interactive credential setup
                print("\nLet's set up permanent LATAM_DATA authentication.")
                if create_synapse_config():
                    try:
                        syn = synapseclient.Synapse()
                        syn.login()
                        print("Logged in using new LATAM_DATA credentials")
                        login_successful = True
                    except Exception as e:
                        print(f"New credentials login failed: {e}")
        
        if not login_successful:
            print("Authentication failed. Please check your LATAM_DATA credentials.")
            print("\nTo get LATAM_DATA credentials:")
            print("1. Go to https://www.synapse.org/")
            print("2. Log in to your account")
            print("3. Go to Account Settings > Personal Access Tokens")
            print("4. Create a new token named 'LATAM_DATA'")
            print("5. Make sure you have access to syn53972968")
            return None
        
        # Set download location for LATAM_DATA
        download_dir = Path("/home/dev0v/Downloads/LATAM_DATA_MRI")
        download_dir.mkdir(exist_ok=True)
        
        print(f"Downloading LATAM_DATA to: {download_dir}")
        print("This may take a while depending on the dataset size...")
        
        # Download files from LATAM_DATA Synapse folder
        # Using the correct folder ID: syn53972968
        print("Starting download from LATAM_DATA folder (syn53972968)...")
        
        # Sync entire LATAM_DATA folder
        files = synapseutils.syncFromSynapse(syn, 'syn53972968', path=str(download_dir))
        
        print(f"LATAM_DATA download completed!")
        print(f"Downloaded {len(files)} files")
        
        # List downloaded files (first 10 to avoid overwhelming output)
        print("\nDownloaded files (showing first 10):")
        for i, file_path in enumerate(files[:10]):
            print(f"  {i+1}. {Path(file_path).name}")
        
        if len(files) > 10:
            print(f"  ... and {len(files) - 10} more files")
            
        return download_dir
        
    except Exception as e:
        print(f"Error downloading LATAM_DATA from Synapse: {e}")
        print("\nTroubleshooting steps:")
        print("1. Verify your internet connection")
        print("2. Check that your LATAM_DATA token has access to syn53972968")
        print("3. Ensure you have enough disk space")
        print("4. Try running the script again")
        return None

def list_LATAM_DATA_contents():
    """
    List contents of the LATAM_DATA Synapse folder to see what's available
    """
    synapseclient, synapseutils = check_and_import_synapse()
    if not synapseclient:
        return None
        
    syn = synapseclient.Synapse()
    
    # Try to login with existing credentials
    try:
        syn.login()
        print("Logged in to check LATAM_DATA contents")
    except Exception as e:
        print(f"Config file login failed: {e}")
        print("Trying direct token authentication...")
        
        # Try direct token login
        syn = login_with_token()
        if not syn:
            print("All authentication methods failed.")
            print("Please set up credentials first.")
            return None
    
    try:
        # Get LATAM_DATA folder info
        entity = syn.get('syn53972968', downloadFile=False)
        print(f"LATAM_DATA Entity: {entity.name}")
        print(f"Type: {type(entity)}")
        
        # List children if it's a folder/project
        if hasattr(entity, 'id'):
            children = list(syn.getChildren(entity.id))
            print(f"Found {len(children)} items in LATAM_DATA:")
            
            for child in children:
                print(f"  - {child['name']} (ID: {child['id']}, Type: {child['type']})")
                
        return children
                
    except Exception as e:
        print(f"Error listing LATAM_DATA contents: {e}")
        print("This might be due to access permissions or network issues.")
        return None

def manual_installation_guide():
    """
    Print manual installation instructions
    """
    print("\n" + "="*60)
    print("LATAM_DATA SYNAPSE SETUP GUIDE")
    print("="*60)
    print("\n1. Install synapseclient using pip:")
    print("   pip install synapseclient")
    print("\n2. Or if using conda:")
    print("   conda install -c bioconda synapseclient")
    print("\n3. Or if using virtual environment:")
    print("   source venv/bin/activate")
    print("   pip install synapseclient")
    print("\n4. Get your LATAM_DATA Personal Access Token:")
    print("   - Go to https://www.synapse.org/")
    print("   - Log in to your account")
    print("   - Go to Account Settings > Personal Access Tokens")
    print("   - Create a new token named 'LATAM_DATA'")
    print("   - Save the token securely")
    print("\n5. Manual Python commands (alternative to this script):")
    print("   python")
    print("   import synapseclient")
    print("   import synapseutils")
    print("   syn = synapseclient.Synapse()")
    print("   syn.login(authToken='your_LATAM_DATA_token_here')")
    print("   destination_folder = '/home/dev0v/Downloads/LATAM_DATA_MRI'")
    print("   files = synapseutils.syncFromSynapse(syn, 'syn53972968', path=destination_folder)")
    print("\nAfter installation, run this script again.")
    print("="*60)

if __name__ == "__main__":
    print("LATAM_DATABASE Synapse Download Script")
    print("=" * 50)
    
    # Check if synapseclient is available
    synapseclient, synapseutils = check_and_import_synapse()
    
    if not synapseclient:
        manual_installation_guide()
        sys.exit(1)
    
    # Check if credentials exist
    config_path = Path.home() / ".synapseConfig"
    if not config_path.exists():
        print("\nNo LATAM_DATABASE Synapse configuration found.")
        print("You can use direct token authentication or set up permanent credentials.")
    
    # Menu for user choice
    print("\nWhat would you like to do?")
    print("1. List LATAM_DATABASE contents (syn53972968)")
    print("2. Download LATAM_DATABASE files")
    print("3. Both (list then download)")
    print("4. Set up permanent credentials")
    print("5. Test direct token login")
    print("6. Show how to get token VALUE")
    print("7. Show manual setup guide")
    
    choice = input("\nEnter choice (1-7): ").strip()
    
    if choice == "1":
        print("\nListing LATAM_DATABASE contents...")
        list_LATAM_DATA_contents()
        
    elif choice == "2":
        print("\nDownloading LATAM_DATABASE...")
        result = download_LATAM_DATA()
        if result:
            print(f"\nLATAM_DATABASE download successful! Files saved to: {result}")
        else:
            print("\nLATAM_DATABASE download failed.")
            
    elif choice == "3":
        print("\n1. Listing LATAM_DATABASE contents...")
        contents = list_LATAM_DATA_contents()
        
        if contents:
            print(f"\nFound {len(contents)} items. Proceed with download? (y/n): ", end="")
            confirm = input().strip().lower()
            
            if confirm == 'y':
                print("\n2. Downloading LATAM_DATABASE...")
                result = download_LATAM_DATA()
                if result:
                    print(f"\nLATAM_DATABASE download successful! Files saved to: {result}")
                else:
                    print("\nLATAM_DATABASE download failed.")
            else:
                print("Download cancelled.")
        else:
            print("Could not list contents. Check your credentials.")
            
    elif choice == "4":
        print("\nSetting up permanent LATAM_DATABASE credentials...")
        if create_synapse_config():
            print("Credentials saved! You can now use options 1-3.")
        else:
            print("Failed to set up credentials.")
            
    elif choice == "5":
        print("\nTesting direct token login...")
        syn = test_direct_login()
        if syn:
            print("Would you like to proceed with listing contents? (y/n): ", end="")
            if input().strip().lower() == 'y':
                try:
                    entity = syn.get('syn53972968', downloadFile=False)
                    children = list(syn.getChildren(entity.id))
                    print(f"Found {len(children)} items in LATAM_DATABASE:")
                    for child in children[:5]:  # Show first 5
                        print(f"  - {child['name']}")
                    if len(children) > 5:
                        print(f"  ... and {len(children)-5} more items")
                except Exception as e:
                    print(f"Error listing contents: {e}")
            
    elif choice == "6":
        show_token_help()
        
    elif choice == "7":
        manual_installation_guide()
        
    else:
        print("Invalid choice.")
        show_token_help()
    
    print("\nScript completed.")