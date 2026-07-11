const express = require('express');
const path = require('path');

const app = express();
const port = process.env.PORT || 3000;
const sourceDirectory = path.resolve(__dirname, '..');

app.get('/', (req, res) => {
    res.sendFile(path.join(sourceDirectory, 'index.html'));
});

app.use(express.static(sourceDirectory));

app.listen(port, () => {
    console.log(`Local server listening at http://localhost:${port}`);
});
