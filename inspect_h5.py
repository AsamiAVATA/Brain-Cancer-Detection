import h5py, os, sys
files = ['models/final_vgg16_model.h5','models/final_resnet50_model.h5','models/final_mobilenet_model.h5','models/best_cnn_model.h5']
out_path = 'h5_attrs.txt'
with open(out_path, 'w', encoding='utf-8') as out:
    for p in files:
        out.write('\n--- ' + p + '\n')
        if not os.path.exists(p):
            out.write('MISSING\n')
            continue
        try:
            with h5py.File(p,'r') as f:
                # print root attrs
                for k,v in f.attrs.items():
                    try:
                        if isinstance(v, bytes):
                            sval = v.decode('utf-8','ignore')
                        else:
                            sval = repr(v)
                        out.write(f'ATTR {k} {type(v).__name__} {sval}\n')
                    except Exception as e:
                        out.write(f'ATTRERR {k} {e}\n')
                # presence of model_weights
                out.write('has_model_weights: ' + str('model_weights' in f) + '\n')
                # list top-level keys
                out.write('top_keys: ' + str(list(f.keys())) + '\n')
                # check if model config exists in attributes
                if 'model_config' in f.attrs:
                    mc = f.attrs['model_config']
                    snippet = repr(mc)[:400]
                    out.write('model_config attr snippet: ' + snippet + '\n')
        except Exception as e:
            out.write('ERROR ' + type(e).__name__ + ' ' + str(e) + '\n')
    out.write('\nDone\n')
