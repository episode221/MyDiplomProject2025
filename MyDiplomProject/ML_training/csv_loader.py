import os
import pandas as pd
import logging
import re

class CSVDataLoader:
    def __init__(self, data_path="data/csv"):
        self.data_path = data_path
        self.expected_columns = [
            'flowid', 'sourceip', 'sourceport', 'destinationip', 'destinationport',
            'protocol', 'timestamp', 'flowduration', 'totalfwdpackets', 'totalbackwardpackets',
            'totallengthoffwdpackets', 'totallengthofbwdpackets', 'fwdpacketlengthmax',
            'fwdpacketlengthmin', 'fwdpacketlengthmean', 'fwdpacketlengthstd', 'bwdpacketlengthmax',
            'bwdpacketlengthmin', 'bwdpacketlengthmean', 'bwdpacketlengthstd', 'flowbytess',
            'flowpacketss', 'flowiatmean', 'flowiatstd', 'flowiatmax', 'flowiatmin', 'fwdiattotal',
            'fwdiattmean', 'fwdiattstd', 'fwdiattmax', 'fwdiattmin', 'bwdiattotal', 'bwdiattmean',
            'bwdiattstd', 'bwdiattmax', 'bwdiattmin', 'fwdpshflags', 'bwdpshflags', 'fwdupgflags',
            'bwdupgflags', 'fwdheaderlength', 'bwdheaderlength', 'fwdpacketss', 'bwdpacketss',
            'minpacketlength', 'maxpacketlength', 'packetlengthmean', 'packetlengthstd',
            'packetlengthvariance', 'finflagcount', 'synflagcount', 'rstflagcount', 'pshflagcount',
            'ackflagcount', 'urgflagcount', 'cweflagcount', 'eceflagcount', 'downupratio',
            'averagepacketsize', 'avgfwdsegmentsize', 'avgbwdsegmentsize', 'fwdavgbytesbulk',
            'fwdavgpacketsbulk', 'fwdavgbulkrate', 'bwdavgbytesbulk', 'bwdavgpacketsbulk',
            'bwdavgbulkrate', 'subflowfwdpackets', 'subflowfwdbytes', 'subflowbwdpackets',
            'subflowbwdbytes', 'initwinbytesforward', 'initwinbytesbackward', 'actdataptrfwd',
            'minsegsizeforward', 'activemean', 'activestd', 'activemax', 'activemin', 'idlemean',
            'idlestd', 'idlemax', 'idlemin', 'label'
        ]

    def _normalize_name(self, name):
        # Унификация названий столбцов
        return re.sub(r'[^a-z0-9_]', '', str(name).strip().lower())

    def load_data(self, dataset_type):
        path = os.path.join(self.data_path, dataset_type)
        dfs = []
        for file in os.listdir(path):
            if not file.endswith(".csv"):
                continue
            try:
                df = pd.read_csv(
                    os.path.join(path, file),
                    encoding='windows-1252',
                    on_bad_lines='skip',
                    engine='python'
                )
                # Нормализация названий
                df.columns = [self._normalize_name(col) for col in df.columns]
                logging.info(f"Loaded {file} with columns: {df.columns.tolist()}")
                
                # Проверка обязательных столбцов
                if 'label' not in df.columns:
                    raise ValueError(f"'label' column missing in {file}")
                    
                dfs.append(df)
            except Exception as e:
                logging.error(f"Error in {file}: {str(e)}")
        return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()