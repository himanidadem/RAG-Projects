import sqlite3

#connect to sqlite databse
conn=sqlite3.connect("student.db")

#create a cursor object to execute SQL queries
cursor=conn.cursor()

#create a table
cursor.execute("""CREATE TABLE STUDENT(NAME VARCHAR(25),CLASS VARCHAR(25),SECTION VARCHAR(25),MARKS INT)""")

#add records in the database
cursor.execute('''Insert Into STUDENT values('Sai','Data Science','A',86)''')
cursor.execute('''Insert Into STUDENT values('Jacob','DEVOPS','A',50)''')
cursor.execute('''Insert Into STUDENT values('Dileep','DEVOPS','A',35)''')
cursor.execute('''Insert Into STUDENT values('Himani','Data Science','A',90)''')
cursor.execute('''Insert Into STUDENT values('Sadaf','Data Science','B',100)''')
cursor.execute('''Insert Into STUDENT values('Mukesh','Data Science','A',86)''')


#display all the records
for row in cursor.execute("SELECT * FROM STUDENT"):
    print(row)
conn.commit()
conn.close()
