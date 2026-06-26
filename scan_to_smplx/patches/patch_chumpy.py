#!/usr/bin/env python3
"""
Patch chumpy for NumPy 2.0 compatibility WITHOUT importing it first.
Fixes the np.float_ deprecation issue.
"""

import os
import sys
import shutil
import site

def find_chumpy_init():
    """Find chumpy __init__.py without importing it."""
    
    # Check all site-packages directories
    site_packages = site.getsitepackages() + [site.getusersitepackages()]
    
    for sp in site_packages:
        if sp and os.path.exists(sp):
            chumpy_path = os.path.join(sp, 'chumpy', '__init__.py')
            if os.path.exists(chumpy_path):
                return chumpy_path
    
    # Also check sys.path
    for path in sys.path:
        if 'site-packages' in path or 'dist-packages' in path:
            chumpy_path = os.path.join(path, 'chumpy', '__init__.py')
            if os.path.exists(chumpy_path):
                return chumpy_path
    
    return None

def patch_chumpy():
    """Patch chumpy for NumPy 2.0 compatibility."""
    
    print("="*70)
    print("  Chumpy NumPy 2.0 Compatibility Patcher")
    print("="*70)
    
    # Find chumpy
    chumpy_init = find_chumpy_init()
    
    if not chumpy_init:
        print("\n✗ ERROR: Could not find chumpy installation")
        print("  Is chumpy installed? Try: pip install chumpy")
        return False
    
    print(f"\n✓ Found chumpy at: {chumpy_init}")
    
    # Backup
    backup = chumpy_init + ".backup"
    if not os.path.exists(backup):
        shutil.copy2(chumpy_init, backup)
        print(f"✓ Created backup: {backup}")
    else:
        print(f"ℹ Backup already exists: {backup}")
    
    # Read the file
    with open(chumpy_init, 'r') as f:
        lines = f.readlines()
    
    print(f"\nAnalyzing {len(lines)} lines...")
    
    # Track changes
    changes_made = False
    
    # Fix the deprecated NumPy types
    replacements = {
        'np.float_': 'np.float64',
        'np.int_': 'np.int64',
        'np.bool_': 'bool',
        'np.unicode_': 'str',
        'np.str_': 'str',
        'np.object_': 'object',
        'np.complex_': 'np.complex128',
    }
    
    new_lines = []
    for line_num, line in enumerate(lines, 1):
        original_line = line
        for old, new in replacements.items():
            if old in line:
                line = line.replace(old, new)
                if line != original_line:
                    print(f"  Line {line_num}: {old} → {new}")
                    changes_made = True
                    original_line = line  # Update for next replacement
        new_lines.append(line)
    
    if changes_made:
        # Write the patched file
        try:
            with open(chumpy_init, 'w') as f:
                f.writelines(new_lines)
            print("\n✓ Successfully patched chumpy!")
            print(f"  Original saved as: {backup}")
            
            # Test the import
            print("\nTesting import...")
            try:
                import chumpy
                print("✓ Chumpy imports successfully!")
                return True
            except Exception as e:
                print(f"✗ Import test failed: {e}")
                print("  Restoring backup...")
                shutil.copy2(backup, chumpy_init)
                return False
                
        except Exception as e:
            print(f"\n✗ Error writing patched file: {e}")
            if os.path.exists(backup):
                print("  Restoring backup...")
                shutil.copy2(backup, chumpy_init)
            return False
    else:
        print("\n⚠ No changes needed - chumpy may already be patched")
        print("  or use different syntax.")
        
        # Try importing to check
        try:
            import chumpy
            print("\n✓ Chumpy imports successfully - no patch needed!")
            return True
        except Exception as e:
            print(f"\n✗ Chumpy still fails to import: {e}")
            print("\n  RECOMMENDATION: Downgrade NumPy instead:")
            print("  pip install 'numpy<2.0'")
            return False

def main():
    success = patch_chumpy()
    
    print("\n" + "="*70)
    if success:
        print("  ✓ SUCCESS - You can now use chumpy with NumPy 2.0!")
    else:
        print("  ✗ PATCH FAILED - Use alternative solution:")
        print("     pip install 'numpy<2.0'")
    print("="*70)
    
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())