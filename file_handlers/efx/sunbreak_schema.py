"""Rise-specific layouts absent from the imported REE-Lib schema.

Layout reference: https://github.com/NSACloud/MHR-EFX-Template/blob/master/RISE_EFX.bt
Names marked unknown retain the template's unresolved semantics.
"""
from copy import deepcopy


DEPTH_SCALARS = ('ModeValue1', 'ModeValue2', 'ModeValue3', 'ParameterPair0', 'ParameterPair1',
                 'DripSpeed0', 'DripSpeed1', 'DripLength0', 'DripLength1', 'DripThreshold')


def extend_schema(schema, version):
    if version != 2818730:
        return
    # Sunbreak stores this render scalar after the particle size/range pairs.
    # Billboard reader RVA 0x431af30: Rotation at body+24, SizeScalar at +32.
    for name, after in (("TypeRibbonLength", "ShadowMultiplier"),
                        ("TypeGpuRibbonLength", "TextureRepeatNum"),
                        ("TypeBillboard3D", "SizeY"),
                        ("TypeGpuBillboard", "SizeScalar")):
        fields = schema["AttributeTypes"][name]["Fields"]
        alpha = next(field for field in fields if field["Name"] == "AlphaRate")
        fields.remove(alpha)
        fields.insert(next(i for i, field in enumerate(fields) if field["Name"] == after) + 1, alpha)
    # Native Sunbreak image SHA256: 901750507545b54c7238969c77239205a30bebbf5a6273eb22eb87772285c281.
    # Setters at RVA 0x432827a / 0x4328389, reader 0x4328be0 and runtime copy
    # 0x4328dca map these serialized fields to their native shader parameters.
    # Keep the imported keys stable for existing JSON and mod-building scripts.
    shader_labels = {
        "Saturation": ("SoftParticleDistance", "Fade distance where particles intersect scene depth."),
        "LayerNegative": ("DepthBias", "Offsets rendered depth without moving the effect in world space."),
    }
    for descriptor in schema["AttributeTypes"]["ShaderSettings"]["Fields"]:
        if descriptor["Name"] in shader_labels:
            label, description = shader_labels[descriptor["Name"]]
            descriptor.update(DisplayName=label, Description=description)
    # CPU RibbonLength: RVA 0x43f1570 reads repeat bit 4 and front-direction bit 5;
    # RVA 0x43f07e4 names front modes ParallelCamera (0) and ToCamera (1).
    ribbon_flags = next(f for f in schema["AttributeTypes"]["TypeRibbonLength"]["Fields"]
                        if f["Name"] == "BlendFlags")
    ribbon_flags["BitNames"] = {"4": "Use TextureRepeatNum", "5": "ToCamera (unchecked: ParallelCamera)"}
    ribbon_flags["Description"] = "Bits 4 and 5 control texture repetition and camera facing."
    # ID 168 reads one bitset word, twelve assignments and a length-prefixed
    # solver. ID 169 reads a mode word and ten floats, with no solver.
    expression = deepcopy(schema['AttributeTypes']['LifeExpression']['Fields'])
    bits, assignment, *_, solver = expression
    definitions = {
        "DirectionalFieldParameterExpression": (168, [
            dict(bits, FlagTarget="12"),
            *(dict(assignment, Name=f"Assignment{i}") for i in range(12)), solver,
        ]),
        "DepthOperator": (169, [{"Name": "Flags", "FieldType": "U32"}] + [
            {"Name": name, "FieldType": "F32"} for name in DEPTH_SCALARS
        ]),
        # Nine native instances share this 124-byte layout; field meanings are unresolved.
        "Transform2DModifier": (7, [{"Name": "unknown0", "FieldType": "U32"}] + [
            {"Name": f"unknown{index}", "FieldType": "F32"} for index in range(1, 31)
        ]),
        "EmitMask": (213, [{"Name": "mask", "FieldType": "U32"}]),
        "RgbCommon": (208, [{"Name": "Color", "FieldType": "Color"}] + [
            {"Name": f"unknown{index}", "FieldType": "Color" if index == 3 else "F32" if index < 7 else "U32"}
            for index in range(22)
        ]),
    }
    for name, (type_id, fields) in definitions.items():
        schema["AttributeTypes"][name] = {
            "TypeID": type_id, "Name": name, "Classname": f"REasy.Efx.Sunbreak.{name}",
            "Fields": fields, "BoneRelation": False,
        }
    # In Rise the GPU mesh has the same nine playback words as TypeMesh.
    # Its texture count and first UTF-16 length are at body +124 and +128.
    gpu_mesh = schema['AttributeTypes']['TypeGpuMesh']['Fields']
    playback = ('PartsStartNo', 'PlaySpeed', 'PlaySpeedCoef', 'PlayType', 'PlayOrder', 'RotationOrder')
    cpu_fields = {f['Name']: f for f in schema['AttributeTypes']['TypeMesh']['Fields']}
    start = next(i for i, f in enumerate(gpu_mesh) if f['Name'] == 'RotationX')
    gpu_mesh[start:start] = [deepcopy(cpu_fields[key]) for key in playback]
    for descriptor in gpu_mesh:
        if descriptor['Name'] == 'texBlockLength':
            descriptor.update(ByteCountOf='texturePaths')
        elif descriptor['Name'] == 'texCount':
            descriptor.update(CountOf='texturePaths')
    lightning = schema["AttributeTypes"]["TypeGpuLightning3D"]
    lightning["BoneRelation"] = True
    lightning["BoneFields"] = ["str1", "str2", "str3"]
    for descriptor in lightning["Fields"]:
        if descriptor["Name"] in ("str1Len", "str2Len", "str3Len"):
            descriptor.update(Flag="StringLength", FlagTarget=descriptor["Name"][:-3])
    materials = [(schema['Structs']['ReeLib.Efx.Structs.Common.EfxMaterialStructV1'], 2),
                 (schema['Structs']['ReeLib.Efx.Structs.Common.EfxMaterialStructV2'], 1),
                 (schema['AttributeTypes']['TypeMesh'], 1)]
    for definition, divisor in materials:
        for descriptor in definition['Fields']:
            if descriptor['Name'] in ('texBlockSize', 'texPathBlockLength'):
                descriptor.update(ByteCountOf='texPaths', ByteCountDivisor=divisor)
    for descriptor in schema['AttributeTypes']['TypeMeshClip']['Fields']:
        if descriptor['Name'] == 'clipHeader':
            descriptor.update(CountOf='clipData', CountMultiplier=2, CountLowMask=1)
    # Rise has one flags word and 29 assignment slots (RISE_EFX.bt), not DD2's two words.
    expression = schema['AttributeTypes']['TypeLightning3DExpression']['Fields']
    expression[0].update(FixedLength=1, FlagTarget='29')
    expression.insert(-1, {'Name': 'unkn29', 'FieldType': 'S32', 'Classname': 'ReeLib.Efx.Structs.Common.ExpressionAssignType'})
    for descriptor in schema['AttributeTypes']['TypeMeshExpression']['Fields']:
        if descriptor['Name'] == 'indicesCount':
            descriptor.update(CountOf='materialIndices')
    for descriptor in schema['AttributeTypes']['PtPathTranslate']['Fields']:
        if descriptor['Name'] == 'dataSize':
            descriptor.update(CountOf='substruct2')
