"""Which Sketchfab models the street uses, and how to bring each to real size.

fit: ('h', metres) scales so the robust height matches, ('l', metres) uses the longest horizontal side.
front: which glTF axis the model's front faces ('+z', '-z', '+x', '-x'). After normalising, every model's
front points to +z, so placing it is just a yaw.
"""
MODELS = {
    # buildings
    'nyc':      dict(uid='258cac58', kind='building', fit=('h', 24.0), front='+z'),
    'sclater':  dict(uid='760bb4f8', kind='building', fit=('h', 12.5), front='+z'),
    'apart':    dict(uid='7f77793a', kind='building', fit=('h', 21.0), front='+z'),
    'loft':     dict(uid='961d85bf', kind='building', fit=('h', 27.0), front='+z'),
    'block':    dict(uid='45579f49', kind='building', fit=('h', 16.5), front='+z'),
    'hotel':    dict(uid='a2fb8e40', kind='building', fit=('h', 96.0), front='+z'),
    'tower':    dict(uid='2305f0fe', kind='building', fit=('h', 88.0), front='+z'),
    'office':   dict(uid='1bed6986', kind='building', fit=('h', 58.0), front='+z'),
    # vehicles (length)
    'sedan':    dict(uid='58c33766', kind='car', fit=('l', 4.90), front='+z'),
    'oldcar':   dict(uid='67c84e4d', kind='car', fit=('l', 4.48), front='+z'),
    'p405':     dict(uid='b9b69099', kind='car', fit=('l', 4.41), front='+z'),
    'pickup':   dict(uid='652324cc', kind='car', fit=('l', 5.89), front='+z'),
    'van':      dict(uid='ed2a0b37', kind='car', fit=('l', 5.69), front='+z'),
    'wagon':    dict(uid='ee2fd85e', kind='car', fit=('l', 5.50), front='-z'),
    'sprinter': dict(uid='f69de131', kind='car', fit=('l', 6.80), front='+z'),
    'bus':      dict(uid='f4910577', kind='car', fit=('l', 12.0), front='+z'),
    # street furniture
    'lamp':     dict(uid='6881aa1e', kind='prop', fit=('h', 6.2), front='+z'),
    'pole':     dict(uid='7cb81ca1', kind='prop', fit=('h', 10.0), front='+z'),
    'bench':    dict(uid='07fb4d36', kind='prop', fit=('h', 1.05), front='+z'),
    'bins':     dict(uid='f61aeec1', kind='prop', fit=('h', 1.07), front='+z'),
    'hydrant':  dict(uid='d021f42e', kind='prop', fit=('h', 0.78), front='+z'),
    'busstop':  dict(uid='f0e7ff79', kind='prop', fit=('h', 2.6), front='+z'),
    'oak':      dict(uid='d841c3bc', kind='tree', fit=('h', 9.5), front='+z'),
    'oak1':     dict(uid='d841c3bc', kind='tree', fit=('h', 9.5), front='+z', only='treelarge'),  # the big tree of the oak group alone, for the kerb
    'oaks':     dict(uid='d841c3bc', kind='tree', fit=('h', 7.5), front='+z'),
}
