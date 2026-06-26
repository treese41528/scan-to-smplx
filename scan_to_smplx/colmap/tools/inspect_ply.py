#!/usr/bin/env python3
"""
Inspect PLY file header to see all available properties.
Usage: python inspect_ply.py file.ply
"""

import sys
from pathlib import Path

def inspect_ply(filepath):
    """Parse and display PLY header information."""
    
    print(f"Inspecting: {filepath}")
    print("=" * 60)
    
    with open(filepath, 'rb') as f:
        # Read header
        header_lines = []
        while True:
            line = f.readline().decode('ascii', errors='ignore').strip()
            header_lines.append(line)
            if line == 'end_header':
                break
            if len(header_lines) > 100:  # Safety limit
                print("ERROR: Header too long or malformed")
                return
        
        header_end_pos = f.tell()
    
    # Parse header
    format_type = None
    elements = []
    current_element = None
    
    for line in header_lines:
        parts = line.split()
        if not parts:
            continue
            
        if parts[0] == 'format':
            format_type = ' '.join(parts[1:])
            
        elif parts[0] == 'element':
            if current_element:
                elements.append(current_element)
            current_element = {
                'name': parts[1],
                'count': int(parts[2]),
                'properties': []
            }
            
        elif parts[0] == 'property':
            if current_element:
                if parts[1] == 'list':
                    # List property (e.g., vertex_indices for faces)
                    prop = {
                        'type': 'list',
                        'count_type': parts[2],
                        'value_type': parts[3],
                        'name': parts[4]
                    }
                else:
                    # Scalar property
                    prop = {
                        'type': parts[1],
                        'name': parts[2]
                    }
                current_element['properties'].append(prop)
    
    if current_element:
        elements.append(current_element)
    
    # Display results
    print(f"Format: {format_type}")
    print(f"Header size: {header_end_pos} bytes")
    print()
    
    for elem in elements:
        print(f"Element: {elem['name']} ({elem['count']:,} items)")
        print("-" * 40)
        
        for prop in elem['properties']:
            if prop['type'] == 'list':
                print(f"  • {prop['name']:<20} list<{prop['count_type']}, {prop['value_type']}>")
            else:
                print(f"  • {prop['name']:<20} {prop['type']}")
        print()
    
    # Summary
    print("=" * 60)
    print("SUMMARY - Properties to preserve:")
    print()
    
    for elem in elements:
        if elem['name'] == 'vertex':
            prop_names = [p['name'] for p in elem['properties']]
            
            # Categorize properties
            position = [p for p in prop_names if p in ['x', 'y', 'z']]
            normals = [p for p in prop_names if p in ['nx', 'ny', 'nz']]
            colors = [p for p in prop_names if p in ['red', 'green', 'blue', 'alpha', 'r', 'g', 'b', 'a']]
            other = [p for p in prop_names if p not in position + normals + colors]
            
            print(f"  Position: {position}")
            print(f"  Normals:  {normals if normals else 'NONE'}")
            print(f"  Colors:   {colors if colors else 'NONE'}")
            if other:
                print(f"  OTHER:    {other}  <-- MAY BE LOSING THESE!")
            print()


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python inspect_ply.py <file.ply>")
        sys.exit(1)
    
    filepath = Path(sys.argv[1])
    if not filepath.exists():
        print(f"ERROR: File not found: {filepath}")
        sys.exit(1)
    
    inspect_ply(filepath)