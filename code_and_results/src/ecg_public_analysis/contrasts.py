
def arm(cell):
    if cell['family'] == 'E5':
        fraction = '25' if '__f25__' in cell['cell_id'] else '50'
        return f'E5/{fraction}/{cell["method"]}'
    return f'{cell["family"]}/{cell["method"]}'

def definitions(cells):
    rows = []
    def add(name, coefficients, family='descriptive', k=1, primary=False):
        rows.append(dict(contrast_id=name, coefficients=coefficients,
                         multiplicity_family=family, family_size=k, primary=primary))
    m, b = 'E1/M_FULL', 'E1/C_AUX_STEMI'
    add('PRIMARY_M_MINUS_BSTAR', {m:1,b:-1}, 'primary', primary=True)
    for method in sorted({c['method'] for c in cells if c['family']=='E1'}-{'M_FULL','C_AUX_STEMI'}):
        add('M_MINUS_'+method, {m:1, 'E1/'+method:-1})
    for name, coef in [
        ('NEG_RANDOM_POS', {'F10':1,'F00':-1}),
        ('NEG_ACROSS_POS', {'F11':1,'F01':-1}),
        ('POS_RANDOM_NEG', {'F01':1,'F00':-1}),
        ('POS_COND_NEG', {'F11':1,'F10':-1}),
        ('INTERACTION', {'F11':1,'F10':-1,'F01':-1,'F00':1})]:
        add('E2_'+name, {'E2/'+a:v for a,v in coef.items()},'E2',5)
    for name, coef in [('REAL_MINUS_SHUF2031',{'REAL':1,'SHUF2031':-1}),
                       ('REAL_MINUS_SHUF2032',{'REAL':1,'SHUF2032':-1}),
                       ('REAL_MINUS_MEAN_SHUFFLE',{'REAL':1,'SHUF2031':-.5,'SHUF2032':-.5})]:
        add('E3_'+name, {'E3/'+a:v for a,v in coef.items()},'E3',3)
    for f in ('25','50'):
        coef={f'E5/{f}/M_FULL':1,f'E5/{f}/BSTAR':-1}
        add('E5_D'+f,coef,'E5',4)
        add('E5_D'+f+'_MINUS_D100',{**coef,m:-1,b:1},'E5',4)
    add('E6_D500_MINUS_D250',{'E6/M_FULL':1,'E6/BSTAR':-1,m:-1,b:1},'E6',1)
    return rows

def contrast_values(matrix, cells, coefficients):

    import numpy as np
    index={(arm(c),c['seed']):i for i,c in enumerate(cells)}
    return np.mean([sum(v*matrix[...,index[(a,s)]] for a,v in coefficients.items())
                    for s in (2027,2028,2029)],axis=0)
