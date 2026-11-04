# pip install compute_rhino3d and rhino3dm
import compute_rhino3d.Util
import compute_rhino3d.Grasshopper as gh
import rhino3dm
import json

compute_rhino3d.Util.url = 'http://localhost:6500/'

# create DataTree for each input
input_trees = []
tree = gh.DataTree("payload_json")
tree.Append([{0}], ["\"{\\r\\n  \\\"units\\\": {\\r\\n    \\\"length\\\": \\\"m\\\",\\r\\n    \\\"area\\\": \\\"m2\\\",\\r\\n    \\\"force\\\": \\\"N\\\"\\r\\n  },\\r\\n  \\\"model_type\\\": \\\"planar_pin_jointed_truss\\\",\\r\\n  \\\"nodes\\\": [\\r\\n    {\\r\\n      \\\"id\\\": \\\"B0\\\",\\r\\n      \\\"xyz\\\": [\\r\\n        0.0,\\r\\n        0.0,\\r\\n        0.0\\r\\n      ]\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"B1\\\",\\r\\n      \\\"xyz\\\": [\\r\\n        2.5,\\r\\n        0.0,\\r\\n        0.0\\r\\n      ]\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"B2\\\",\\r\\n      \\\"xyz\\\": [\\r\\n        5.0,\\r\\n        0.0,\\r\\n        0.0\\r\\n      ]\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"B3\\\",\\r\\n      \\\"xyz\\\": [\\r\\n        7.5,\\r\\n        0.0,\\r\\n        0.0\\r\\n      ]\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"B4\\\",\\r\\n      \\\"xyz\\\": [\\r\\n        10.0,\\r\\n        0.0,\\r\\n        0.0\\r\\n      ]\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"T0\\\",\\r\\n      \\\"xyz\\\": [\\r\\n        1.25,\\r\\n        0.0,\\r\\n        2.2\\r\\n      ]\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"T1\\\",\\r\\n      \\\"xyz\\\": [\\r\\n        3.75,\\r\\n        0.0,\\r\\n        2.2\\r\\n      ]\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"T2\\\",\\r\\n      \\\"xyz\\\": [\\r\\n        6.25,\\r\\n        0.0,\\r\\n        2.2\\r\\n      ]\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"T3\\\",\\r\\n      \\\"xyz\\\": [\\r\\n        8.75,\\r\\n        0.0,\\r\\n        2.2\\r\\n      ]\\r\\n    }\\r\\n  ],\\r\\n  \\\"members\\\": [\\r\\n    {\\r\\n      \\\"id\\\": \\\"BC0\\\",\\r\\n      \\\"start_node\\\": \\\"B0\\\",\\r\\n      \\\"end_node\\\": \\\"B1\\\",\\r\\n      \\\"area_m2\\\": 0.003,\\r\\n      \\\"group\\\": \\\"bottom_chord\\\"\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"D_left_0\\\",\\r\\n      \\\"start_node\\\": \\\"B0\\\",\\r\\n      \\\"end_node\\\": \\\"T0\\\",\\r\\n      \\\"area_m2\\\": 0.002,\\r\\n      \\\"group\\\": \\\"diagonal\\\"\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"D_right_0\\\",\\r\\n      \\\"start_node\\\": \\\"T0\\\",\\r\\n      \\\"end_node\\\": \\\"B1\\\",\\r\\n      \\\"area_m2\\\": 0.002,\\r\\n      \\\"group\\\": \\\"diagonal\\\"\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"BC1\\\",\\r\\n      \\\"start_node\\\": \\\"B1\\\",\\r\\n      \\\"end_node\\\": \\\"B2\\\",\\r\\n      \\\"area_m2\\\": 0.003,\\r\\n      \\\"group\\\": \\\"bottom_chord\\\"\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"D_left_1\\\",\\r\\n      \\\"start_node\\\": \\\"B1\\\",\\r\\n      \\\"end_node\\\": \\\"T1\\\",\\r\\n      \\\"area_m2\\\": 0.002,\\r\\n      \\\"group\\\": \\\"diagonal\\\"\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"D_right_1\\\",\\r\\n      \\\"start_node\\\": \\\"T1\\\",\\r\\n      \\\"end_node\\\": \\\"B2\\\",\\r\\n      \\\"area_m2\\\": 0.002,\\r\\n      \\\"group\\\": \\\"diagonal\\\"\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"BC2\\\",\\r\\n      \\\"start_node\\\": \\\"B2\\\",\\r\\n      \\\"end_node\\\": \\\"B3\\\",\\r\\n      \\\"area_m2\\\": 0.003,\\r\\n      \\\"group\\\": \\\"bottom_chord\\\"\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"D_left_2\\\",\\r\\n      \\\"start_node\\\": \\\"B2\\\",\\r\\n      \\\"end_node\\\": \\\"T2\\\",\\r\\n      \\\"area_m2\\\": 0.002,\\r\\n      \\\"group\\\": \\\"diagonal\\\"\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"D_right_2\\\",\\r\\n      \\\"start_node\\\": \\\"T2\\\",\\r\\n      \\\"end_node\\\": \\\"B3\\\",\\r\\n      \\\"area_m2\\\": 0.002,\\r\\n      \\\"group\\\": \\\"diagonal\\\"\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"BC3\\\",\\r\\n      \\\"start_node\\\": \\\"B3\\\",\\r\\n      \\\"end_node\\\": \\\"B4\\\",\\r\\n      \\\"area_m2\\\": 0.003,\\r\\n      \\\"group\\\": \\\"bottom_chord\\\"\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"D_left_3\\\",\\r\\n      \\\"start_node\\\": \\\"B3\\\",\\r\\n      \\\"end_node\\\": \\\"T3\\\",\\r\\n      \\\"area_m2\\\": 0.002,\\r\\n      \\\"group\\\": \\\"diagonal\\\"\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"D_right_3\\\",\\r\\n      \\\"start_node\\\": \\\"T3\\\",\\r\\n      \\\"end_node\\\": \\\"B4\\\",\\r\\n      \\\"area_m2\\\": 0.002,\\r\\n      \\\"group\\\": \\\"diagonal\\\"\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"TC0\\\",\\r\\n      \\\"start_node\\\": \\\"T0\\\",\\r\\n      \\\"end_node\\\": \\\"T1\\\",\\r\\n      \\\"area_m2\\\": 0.003,\\r\\n      \\\"group\\\": \\\"top_chord\\\"\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"TC1\\\",\\r\\n      \\\"start_node\\\": \\\"T1\\\",\\r\\n      \\\"end_node\\\": \\\"T2\\\",\\r\\n      \\\"area_m2\\\": 0.003,\\r\\n      \\\"group\\\": \\\"top_chord\\\"\\r\\n    },\\r\\n    {\\r\\n      \\\"id\\\": \\\"TC2\\\",\\r\\n      \\\"start_node\\\": \\\"T2\\\",\\r\\n      \\\"end_node\\\": \\\"T3\\\",\\r\\n      \\\"area_m2\\\": 0.003,\\r\\n      \\\"group\\\": \\\"top_chord\\\"\\r\\n    }\\r\\n  ],\\r\\n  \\\"supports\\\": [\\r\\n    {\\r\\n      \\\"node_id\\\": \\\"B0\\\",\\r\\n      \\\"fix\\\": [\\r\\n        true,\\r\\n        true,\\r\\n        true\\r\\n      ]\\r\\n    },\\r\\n    {\\r\\n      \\\"node_id\\\": \\\"B4\\\",\\r\\n      \\\"fix\\\": [\\r\\n        false,\\r\\n        true,\\r\\n        true\\r\\n      ]\\r\\n    }\\r\\n  ],\\r\\n  \\\"loads\\\": [\\r\\n    {\\r\\n      \\\"node_id\\\": \\\"T1\\\",\\r\\n      \\\"force_n\\\": [\\r\\n        0.0,\\r\\n        0.0,\\r\\n        -2500.0\\r\\n      ]\\r\\n    },\\r\\n    {\\r\\n      \\\"node_id\\\": \\\"T2\\\",\\r\\n      \\\"force_n\\\": [\\r\\n        0.0,\\r\\n        0.0,\\r\\n        -2500.0\\r\\n      ]\\r\\n    }\\r\\n  ]\\r\\n}\""])
input_trees.append(tree)

output = gh.EvaluateDefinition('C:\\Users\\rachelmb\\OneDrive\\Documents\\GitHub\\ICSA Digital Thread\\truss_evaluator.gh', input_trees)
if not isinstance(output, dict):
    raise RuntimeError(f"Unexpected Rhino.Compute response type: {type(output).__name__}: {output!r}")

# Recent Compute/Hops versions can omit empty errors and warnings fields.
# The exporter generated by Hops assumes they are always present.
errors = output.get('errors', [])
if errors:
    print('ERRORS')
    for error in errors:
        print(error)
warnings = output.get('warnings', [])
if warnings:
    print('WARNINGS')
    for warning in warnings:
        print(warning)

values = output.get('values')
if values is None:
    print('Unexpected Rhino.Compute response:')
    print(json.dumps(output, indent=2, default=str))
    raise SystemExit(1)
for value in values:
    name = value['ParamName']
    inner_tree = value['InnerTree']
    print(name)
    for path in inner_tree:
        print(path)
        values_at_path = inner_tree[path]
        for value_at_path in values_at_path:
            data = value_at_path['data']
            if isinstance(data, str) and 'archive3dm' in data:
                obj = rhino3dm.CommonObject.Decode(json.loads(data))
                print(obj)
            else:
                print(data)
