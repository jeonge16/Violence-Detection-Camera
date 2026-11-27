import { createServer } from 'http';
import { createReadStream } from 'fs';

function send404Message(response){
    response.writeHead(404, {"Content-Type":"text/plain"});
    response.write("404 Error");
    response.end();
}

function onRequest(request,response){
    if(request.method == 'GET' && request.url == '/'){
        response.writeHead(200,{"Content-Type":"text/html"});
        createReadStream("./index.html").pipe(response);
    }
    else {
        send404Message(response);
    }
}

createServer(onRequest).listen(8080);
console.log('서버 열림');