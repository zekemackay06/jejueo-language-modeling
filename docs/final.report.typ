
// This is a minimal starting document for tracl, a Typst style for ACL.
// See https://typst.app/universe/package/tracl for details.


#import "@preview/tracl:0.8.1": *
#import "@preview/pergamon:0.7.1": *



#show: doc => acl(doc,
  anonymous: false,
  title: [Language Modeling in Jejueo],
  authors: make-authors(
    (
      name: "Zeke Mackay",
      affiliation: [#email("afmackay@wisc.edu")]
    ),
  ),
)


= Introduction

Jejueo (제주어) is the language native to Jeju Island 

 #citet("yang2019jejueo")



// Uncomment this to include your bibliography:
#add-bib-resource(read("references.bib"))
#print-acl-bibliography()