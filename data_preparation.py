# Copy and run this separately to create your CSV files
import pandas as pd
import numpy as np

rows = 100000
data = {'book_id': range(1, rows + 1), 
        'title': [f'Book_{i}' for i in range(rows)], 
        'author_id': np.random.randint(1, 1000, rows), 
        'category_id': np.random.randint(1, 15, rows), 
        'price': np.random.uniform(10, 100, rows)}

pd.DataFrame(data).to_csv('books_data.csv', index=False)

mapping = {'category_id': range(1, 11),
           'category_name': ['Sci-Fi', 'History', 'Tech', 'Poetry', 'Fiction', 
                            'Biography', 'Philosophy', 'Art', 'Cooking', 'Travel']}

pd.DataFrame(mapping).to_csv('category_map.csv', index=False)
print('Files created!')