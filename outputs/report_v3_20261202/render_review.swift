import Foundation
import PDFKit
import AppKit
let input=CommandLine.arguments[1],out=CommandLine.arguments[2]
guard let doc=PDFDocument(url:URL(fileURLWithPath:input)) else {fatalError("PDF unavailable")}
var pages:[[String:Any]]=[]
for i in 0..<doc.pageCount {
 guard let page=doc.page(at:i) else {continue}
 let text=page.string ?? "";pages.append(["page":i+1,"text":text])
 let im=page.thumbnail(of:NSSize(width:900,height:1274),for:.mediaBox)
 if let raw=im.tiffRepresentation,let rep=NSBitmapImageRep(data:raw),let png=rep.representation(using:.png,properties:[:]) {
 try png.write(to:URL(fileURLWithPath:out+"/page-\(i+1).png"))
 }
}
let data=try JSONSerialization.data(withJSONObject:pages,options:[.prettyPrinted,.sortedKeys]);try data.write(to:URL(fileURLWithPath:out+"/pages.json"));print("Rendered \(doc.pageCount) pages")
